use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{
    BlockTarget, Carrier, CellDef, CellId, Func, Op, OpKind, Proj, RBlock, RBlockId, RCallee,
    RTerm, Root, SwitchCase, ValueDef, ValueId,
};
use mires_object::index_vec::IndexVec;
use mires_object::item::{
    AllocatorProvider, ItemKind, ItemMap, LinkJir, Linkage, OptimizationInfo,
};
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId,
    FnBody, GlobalReference, ItemId, Signature, StaticBody, StaticRef, VtableBody, VtableMethod,
};
use mires_object::jir::types::{
    EnumMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
    NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta, TypeDescriptor, TypeId,
    TypeKind, TypeTable,
};

use crate::item::{JsName, LinkItem};

use super::region::ty_may_carry_str;
use super::{
    analyze_plan_with_mode, analyze_reachable_with_mode, compute_fat_region_with_mode,
    FatRegionConfig, FatStrRegion, StrProvenanceMode, StrProvenancePlan,
};

struct FixtureBuilder {
    interns: Interns,
    u8_ty: TypeId,
    usize_ty: TypeId,
    bool_ty: TypeId,
    unit_ty: TypeId,
    ref_str_ty: TypeId,
    ref_slice_u8_ty: TypeId,
    ptr_u8_ty: TypeId,
    ptr_str_ty: TypeId,
    user_struct_ty: TypeId,
    std_iter_ty: TypeId,
}

fn make_desc(
    id: u128,
    kind: TypeKind,
    size: Option<u64>,
    int: Option<(bool, u32)>,
    pointer_form: Option<PointerForm>,
    is_indirect: bool,
) -> TypeDescriptor {
    let id = TypeId(id);
    let align = std::num::NonZeroU64::new(size.unwrap_or(1).max(1)).unwrap();
    let layout = match size {
        Some(sz) => LayoutFacts::sized(sz, align),
        None => LayoutFacts::unsized_layout(0, align),
    };
    let shape = if let Some(pf) = pointer_form {
        JsShape::Pointer(pf)
    } else if let Some((signed, bits)) = int {
        JsShape::Int(IntFacts {
            signed,
            width: IntWidth::from_bits(bits).unwrap(),
        })
    } else {
        JsShape::Plain
    };
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout,
        js: JsFacts {
            is_indirect,
            byte_element: matches!(int, Some((false, 8))),
            shape,
            ..JsFacts::plain(id)
        },
    }
}

impl FixtureBuilder {
    fn new() -> Self {
        let mut interns = Interns::new();
        let u8_ty = TypeId(0);
        let usize_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let unit_ty = TypeId(3);
        let str_ty = TypeId(4);
        let ref_str_ty = TypeId(5);
        let slice_u8_ty = TypeId(6);
        let ref_slice_u8_ty = TypeId(7);
        let ptr_u8_ty = TypeId(8);
        let ptr_str_ty = TypeId(9);
        let user_struct_ty = TypeId(10);
        let std_iter_ty = TypeId(11);

        let mut types = TypeTable::new();
        types.insert(make_desc(
            0,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            },
            Some(1),
            Some((false, 8)),
            None,
            false,
        ));
        types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            Some(4),
            Some((false, 32)),
            None,
            false,
        ));
        types.insert(make_desc(2, TypeKind::Bool, Some(1), None, None, false));
        types.insert(make_desc(
            3,
            TypeKind::Tuple(Vec::new()),
            Some(0),
            None,
            None,
            false,
        ));
        types.insert(make_desc(4, TypeKind::Str, None, None, None, false));
        types.insert(make_desc(
            5,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            Some(8),
            None,
            Some(PointerForm::Str),
            false,
        ));
        types.insert(make_desc(
            6,
            TypeKind::Slice(u8_ty),
            None,
            None,
            None,
            false,
        ));
        types.insert(make_desc(
            7,
            TypeKind::Reference {
                pointee: slice_u8_ty,
                mutable: false,
            },
            Some(8),
            None,
            Some(PointerForm::FatSlice),
            false,
        ));
        types.insert(make_desc(
            8,
            TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: false,
            },
            Some(4),
            None,
            Some(PointerForm::Slot),
            false,
        ));
        types.insert(make_desc(
            9,
            TypeKind::RawPointer {
                pointee: str_ty,
                mutable: false,
            },
            Some(8),
            None,
            Some(PointerForm::FatSlice),
            false,
        ));
        types.insert(make_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 99,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            Some(8),
            None,
            None,
            true,
        ));
        types.insert(make_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            Some(8),
            None,
            None,
            true,
        ));
        interns.types = types;
        Self {
            interns,
            u8_ty,
            usize_ty,
            bool_ty,
            unit_ty,
            ref_str_ty,
            ref_slice_u8_ty,
            ptr_u8_ty,
            ptr_str_ty,
            user_struct_ty,
            std_iter_ty,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "test fixture builder specifies explicit LinkItem metadata fields"
    )]
    fn make_item(
        &self,
        name: &str,
        crate_name: &str,
        crate_id: u64,
        local_hash: u64,
        linkage: Linkage,
        refs: &[&str],
        func: Func,
    ) -> (JsName, LinkItem, Func) {
        let js_name = JsName::new(name.to_owned());
        let mut ref_set = BTreeSet::new();
        for r in refs {
            ref_set.insert(JsName::new((*r).to_owned()));
        }
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id,
                    local_hash,
                },
                instantiation: 1,
            },
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = crate::jir::summary::ItemSummary::synthetic_available(
            js_name.clone(),
            Some(body.item()),
        )
        .with_linkage(linkage.clone());
        let jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
            std::sync::Arc::new(self.interns.clone()),
        );
        let item = LinkItem {
            name: js_name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: ref_set,
            zombies: Vec::new(),
            linkage,
            debug_path: name.to_owned(),
            crate_name: crate_name.to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: OptimizationInfo::default(),
            allocator_provider: AllocatorProvider::Default,
            jir,
        };
        (js_name, item, func)
    }
}

fn val_def(ty: TypeId) -> ValueDef {
    ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    }
}

fn make_func(
    crate_id: u64,
    local_hash: u64,
    param_tys: Vec<TypeId>,
    result_ty: TypeId,
    extra_tys: Vec<TypeId>,
    ops: Vec<Op>,
    term: RTerm,
) -> Func {
    let mut values = Vec::new();
    let mut params = Vec::new();
    for ty in &param_tys {
        let id = ValueId(values.len() as u32);
        params.push(id);
        values.push(val_def(*ty));
    }
    for ty in extra_tys {
        values.push(val_def(ty));
    }
    Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id,
                local_hash,
            },
            instantiation: 1,
        },
        sig: Signature {
            abi: AbiSignature::default(),
            arguments: param_tys,
            result: result_ty,
        },
        values: IndexVec::from(values),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params,
            plain_ops: ops,
            term,
        }]),
    }
}

fn op(result: Option<u32>, kind: OpKind) -> Op {
    Op {
        result: result.map(ValueId),
        origin: OriginId(0),
        kind,
    }
}

fn run_program(items: Vec<(JsName, LinkItem, Func)>, mode: StrProvenanceMode) -> bool {
    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    for (name, item, func) in items {
        table.insert(name.clone(), item);
        funcs.insert(name, Ok(func));
    }
    analyze_reachable_with_mode(&table, &funcs, &BTreeMap::new(), &[], mode)
}

#[test]
fn direct_str_as_ptr_sub_triggers_fat_str() {
    let fb = FixtureBuilder::new();
    let func = make_func(
        99,
        1,
        vec![fb.ref_str_ty, fb.ref_str_ty],
        fb.usize_ty,
        vec![
            fb.ptr_u8_ty,
            fb.ptr_u8_ty,
            fb.usize_ty,
            fb.usize_ty,
            fb.usize_ty,
        ],
        vec![
            op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: fb.ref_str_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(3),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(1),
                    from: fb.ref_str_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(4),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(2),
                    from: fb.ptr_u8_ty,
                    to: fb.usize_ty,
                },
            ),
            op(
                Some(5),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(3),
                    from: fb.ptr_u8_ty,
                    to: fb.usize_ty,
                },
            ),
            op(
                Some(6),
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: ValueId(4),
                    r: ValueId(5),
                    ty: fb.usize_ty,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(6))),
    );
    let item = fb.make_item(
        "main",
        "user",
        99,
        1,
        Linkage::exported("main".into()),
        &[],
        func,
    );
    assert!(run_program(vec![item.clone()], StrProvenanceMode::Auto));
    assert!(!run_program(vec![item], StrProvenanceMode::Off));
}

#[test]
fn pest_ptr_eq_on_str_triggers_fat_str() {
    let fb = FixtureBuilder::new();
    let func = make_func(
        99,
        1,
        vec![fb.ref_str_ty, fb.ref_str_ty],
        fb.bool_ty,
        vec![fb.ptr_str_ty, fb.ptr_str_ty, fb.bool_ty],
        vec![
            op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: fb.ref_str_ty,
                    to: fb.ptr_str_ty,
                },
            ),
            op(
                Some(3),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(1),
                    from: fb.ref_str_ty,
                    to: fb.ptr_str_ty,
                },
            ),
            op(
                Some(4),
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: ValueId(2),
                    r: ValueId(3),
                    ty: fb.ptr_str_ty,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(4))),
    );
    let item = fb.make_item(
        "main",
        "user",
        99,
        1,
        Linkage::exported("main".into()),
        &[],
        func,
    );
    assert!(run_program(vec![item], StrProvenanceMode::Auto));
}

#[test]
fn winnow_two_as_bytes_offset_from_triggers_fat_str() {
    let mut fb = FixtureBuilder::new();
    let offset_sym = fb.interns.intern_str("winnow_offset_from");
    let offset_fn = make_func(
        99,
        2,
        vec![fb.ref_slice_u8_ty, fb.ref_slice_u8_ty],
        fb.usize_ty,
        vec![
            fb.ptr_u8_ty,
            fb.ptr_u8_ty,
            fb.usize_ty,
            fb.usize_ty,
            fb.usize_ty,
        ],
        vec![
            op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: fb.ref_slice_u8_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(3),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(1),
                    from: fb.ref_slice_u8_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(4),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(2),
                    from: fb.ptr_u8_ty,
                    to: fb.usize_ty,
                },
            ),
            op(
                Some(5),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(3),
                    from: fb.ptr_u8_ty,
                    to: fb.usize_ty,
                },
            ),
            op(
                Some(6),
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: ValueId(4),
                    r: ValueId(5),
                    ty: fb.usize_ty,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(6))),
    );
    let main_fn = make_func(
        99,
        1,
        vec![fb.ref_str_ty, fb.ref_str_ty],
        fb.usize_ty,
        vec![fb.ref_slice_u8_ty, fb.ref_slice_u8_ty, fb.usize_ty],
        vec![
            op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(0),
                    from: fb.ref_str_ty,
                    to: fb.ref_slice_u8_ty,
                },
            ),
            op(
                Some(3),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(1),
                    from: fb.ref_str_ty,
                    to: fb.ref_slice_u8_ty,
                },
            ),
            op(
                Some(4),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 99,
                                local_hash: 2,
                            },
                            instantiation: 1,
                        },
                        link_name: offset_sym,
                    },
                    args: vec![ValueId(2), ValueId(3)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(4))),
    );
    let items = vec![
        fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &["winnow_offset_from"],
            main_fn,
        ),
        fb.make_item(
            "winnow_offset_from",
            "user",
            99,
            2,
            Linkage::internal(),
            &[],
            offset_fn,
        ),
    ];
    assert!(run_program(items, StrProvenanceMode::Auto));
}

#[test]
fn single_as_bytes_slice_iter_does_not_trigger() {
    let mut fb = FixtureBuilder::new();
    let off_name = fb.interns.intern_str("ptr_offset_from_unsigned");
    let func = make_func(
        99,
        1,
        vec![fb.ref_str_ty, fb.usize_ty],
        fb.usize_ty,
        vec![
            fb.ref_slice_u8_ty, // 2: b = s.as_bytes()
            fb.ptr_u8_ty,       // 3: ptr = b.as_ptr()
            fb.ptr_u8_ty,       // 4: end = ptr.offset(len)
            fb.std_iter_ty,     // 5: Iter { ptr, end }
            fb.ptr_u8_ty,       // 6: iter.ptr
            fb.ptr_u8_ty,       // 7: iter.end
            fb.bool_ty,         // 8: iter.ptr == iter.end
            fb.usize_ty,        // 9: ptr as usize
            fb.usize_ty,        // 10: const 7
            fb.usize_ty,        // 11: addr & 7
            fb.usize_ty,        // 12: offset_from_unsigned(end, ptr)
        ],
        vec![
            op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(0),
                    from: fb.ref_str_ty,
                    to: fb.ref_slice_u8_ty,
                },
            ),
            op(
                Some(3),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(2),
                    from: fb.ref_slice_u8_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(4),
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: ValueId(3),
                    r: ValueId(1),
                    ty: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(5),
                OpKind::Aggregate {
                    ty: fb.std_iter_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(3), ValueId(4)],
                },
            ),
            op(
                Some(6),
                OpKind::Field {
                    base: ValueId(5),
                    variant: None,
                    field: 0,
                },
            ),
            op(
                Some(7),
                OpKind::Field {
                    base: ValueId(5),
                    variant: None,
                    field: 1,
                },
            ),
            op(
                Some(8),
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: ValueId(6),
                    r: ValueId(7),
                    ty: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(9),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(6),
                    from: fb.ptr_u8_ty,
                    to: fb.usize_ty,
                },
            ),
            op(
                Some(10),
                OpKind::Const(ConstTree::Scalar {
                    bits: 7,
                    width: IntWidth::W32,
                }),
            ),
            op(
                Some(11),
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    l: ValueId(9),
                    r: ValueId(10),
                    ty: fb.usize_ty,
                },
            ),
            op(
                Some(12),
                OpKind::Intrinsic {
                    name: off_name,
                    types: vec![fb.u8_ty],
                    fallback: None,
                    args: vec![ValueId(7), ValueId(6)],
                    track_caller: CallerLocation::None,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(12))),
    );
    let core_dummy = make_func(
        1,
        0,
        vec![],
        fb.unit_ty,
        vec![],
        vec![],
        RTerm::Return(None),
    );
    let items = vec![
        fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &[],
            func,
        ),
        fb.make_item(
            "core_dummy",
            "core",
            1,
            0,
            Linkage::internal(),
            &[],
            core_dummy,
        ),
    ];
    assert!(!run_program(items.clone(), StrProvenanceMode::Auto));
    assert!(run_program(items, StrProvenanceMode::Fat));
}

#[test]
fn memchr_single_slice_distance_and_align_does_not_trigger() {
    let mut fb = FixtureBuilder::new();
    let memchr_sym = fb.interns.intern_str("memchr_scan");
    let as_usize_sym = fb.interns.intern_str("ptr_as_usize");
    let off_name = fb.interns.intern_str("ptr_offset_from");

    let as_usize_fn = make_func(
        99,
        3,
        vec![fb.ptr_u8_ty],
        fb.usize_ty,
        vec![fb.usize_ty],
        vec![op(
            Some(1),
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: ValueId(0),
                from: fb.ptr_u8_ty,
                to: fb.usize_ty,
            },
        )],
        RTerm::Return(Some(ValueId(1))),
    );

    let memchr_fn = make_func(
        99,
        2,
        vec![fb.ref_slice_u8_ty, fb.usize_ty],
        fb.usize_ty,
        vec![
            fb.ptr_u8_ty,
            fb.ptr_u8_ty,
            fb.usize_ty,
            fb.usize_ty,
            fb.usize_ty,
            fb.usize_ty,
        ],
        vec![
            op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: fb.ref_slice_u8_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(3),
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: ValueId(2),
                    r: ValueId(1),
                    ty: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(4),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 99,
                                local_hash: 3,
                            },
                            instantiation: 1,
                        },
                        link_name: as_usize_sym,
                    },
                    args: vec![ValueId(2)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
            op(
                Some(5),
                OpKind::Const(ConstTree::Scalar {
                    bits: 15,
                    width: IntWidth::W32,
                }),
            ),
            op(
                Some(6),
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    l: ValueId(4),
                    r: ValueId(5),
                    ty: fb.usize_ty,
                },
            ),
            op(
                Some(7),
                OpKind::Intrinsic {
                    name: off_name,
                    types: vec![fb.u8_ty],
                    fallback: None,
                    args: vec![ValueId(3), ValueId(2)],
                    track_caller: CallerLocation::None,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(7))),
    );

    let main_fn = make_func(
        99,
        1,
        vec![fb.ref_str_ty, fb.usize_ty],
        fb.usize_ty,
        vec![fb.ref_slice_u8_ty, fb.usize_ty],
        vec![
            op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(0),
                    from: fb.ref_str_ty,
                    to: fb.ref_slice_u8_ty,
                },
            ),
            op(
                Some(3),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 99,
                                local_hash: 2,
                            },
                            instantiation: 1,
                        },
                        link_name: memchr_sym,
                    },
                    args: vec![ValueId(2), ValueId(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(3))),
    );

    let items = vec![
        fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &["memchr_scan"],
            main_fn,
        ),
        fb.make_item(
            "memchr_scan",
            "user",
            99,
            2,
            Linkage::internal(),
            &["ptr_as_usize"],
            memchr_fn,
        ),
        fb.make_item(
            "ptr_as_usize",
            "user",
            99,
            3,
            Linkage::internal(),
            &[],
            as_usize_fn,
        ),
    ];
    assert!(!run_program(items, StrProvenanceMode::Auto));
}

#[test]
fn serde_json_slice_read_struct_does_not_trigger() {
    let fb = FixtureBuilder::new();
    let func = make_func(
        99,
        1,
        vec![fb.ref_str_ty, fb.ptr_u8_ty],
        fb.bool_ty,
        vec![
            fb.ref_slice_u8_ty,
            fb.user_struct_ty,
            fb.ref_slice_u8_ty,
            fb.ptr_u8_ty,
            fb.bool_ty,
        ],
        vec![
            op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(0),
                    from: fb.ref_str_ty,
                    to: fb.ref_slice_u8_ty,
                },
            ),
            op(
                Some(3),
                OpKind::Aggregate {
                    ty: fb.user_struct_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(2)],
                },
            ),
            op(
                Some(4),
                OpKind::Field {
                    base: ValueId(3),
                    variant: None,
                    field: 0,
                },
            ),
            op(
                Some(5),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(4),
                    from: fb.ref_slice_u8_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(6),
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: ValueId(5),
                    r: ValueId(1),
                    ty: fb.ptr_u8_ty,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(6))),
    );
    let item = fb.make_item(
        "main",
        "user",
        99,
        1,
        Linkage::exported("main".into()),
        &[],
        func,
    );
    assert!(!run_program(vec![item], StrProvenanceMode::Auto));
}

#[test]
fn core_internal_provenance_does_not_trigger_normal_programs() {
    let mut fb = FixtureBuilder::new();
    let core_fn_sym = fb.interns.intern_str("core_str_internal");
    let core_fn = make_func(
        1,
        10,
        vec![fb.ref_str_ty],
        fb.usize_ty,
        vec![fb.ptr_u8_ty, fb.usize_ty],
        vec![
            op(
                Some(1),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: fb.ref_str_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(1),
                    from: fb.ptr_u8_ty,
                    to: fb.usize_ty,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(2))),
    );
    let main_fn = make_func(
        99,
        1,
        vec![fb.ref_str_ty],
        fb.usize_ty,
        vec![fb.usize_ty],
        vec![op(
            Some(1),
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 10,
                        },
                        instantiation: 1,
                    },
                    link_name: core_fn_sym,
                },
                args: vec![ValueId(0)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        )],
        RTerm::Return(Some(ValueId(1))),
    );
    let items = vec![
        fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &["core_str_internal"],
            main_fn,
        ),
        fb.make_item(
            "core_str_internal",
            "core",
            1,
            10,
            Linkage::internal(),
            &[],
            core_fn,
        ),
    ];
    assert!(!run_program(items, StrProvenanceMode::Auto));
}

fn build_fmt_arguments_test(args_crate_id: u64, taint_args_field: bool) -> bool {
    let mut fb = FixtureBuilder::new();
    let template_key = fb.interns.intern_str("template");
    let args_key = fb.interns.intern_str("args");
    let variant_name = fb.interns.intern_str("Arguments");
    let mut args_desc = make_desc(
        20,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: args_crate_id,
                local_hash: 42,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: variant_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(template_key),
                        ty: fb.ptr_u8_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(args_key),
                        ty: fb.ptr_u8_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        Some(8),
        None,
        None,
        true,
    );
    args_desc.name = Some(fb.interns.intern_str("core::fmt::Arguments"));
    let args_ty = TypeId(20);
    fb.interns.types.insert(args_desc);

    // Register crate_id = 1 as stdlib (`core`) via a reachable dummy core item.
    let core_noop_sym = fb.interns.intern_str("core_noop");
    let core_noop = make_func(
        1,
        10,
        vec![],
        fb.unit_ty,
        vec![],
        vec![],
        RTerm::Return(None),
    );

    let (template_field, args_field) = if taint_args_field {
        (ValueId(1), ValueId(2))
    } else {
        (ValueId(2), ValueId(1))
    };
    let main_fn = make_func(
        99,
        1,
        vec![fb.ref_str_ty, fb.ptr_u8_ty],
        fb.unit_ty,
        vec![fb.ptr_u8_ty, args_ty, fb.unit_ty, fb.unit_ty],
        vec![
            op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: fb.ref_str_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(3),
                OpKind::Aggregate {
                    ty: args_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![template_field, args_field],
                },
            ),
            op(
                Some(4),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 10,
                            },
                            instantiation: 1,
                        },
                        link_name: core_noop_sym,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
            op(
                Some(5),
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: fb.ptr_u8_ty,
                    },
                    args: vec![ValueId(1), ValueId(3)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
        ],
        RTerm::Return(None),
    );
    let items = vec![
        fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &["core_noop"],
            main_fn,
        ),
        fb.make_item(
            "core_noop",
            "core",
            1,
            10,
            Linkage::internal(),
            &[],
            core_noop,
        ),
    ];
    run_program(items, StrProvenanceMode::Auto)
}

#[test]
fn fmt_arguments_from_str_to_dyn_write_does_not_trigger() {
    assert!(
        !build_fmt_arguments_test(1, false),
        "core::fmt::Arguments::from_str template pointer passed to dyn fmt::Write must not force fat_str"
    );
}

#[test]
fn fmt_arguments_with_str_raw_in_args_field_still_triggers() {
    assert!(
        build_fmt_arguments_test(1, true),
        "StrRaw passed via core::fmt::Arguments.args (e.g. write!(w, \"{{:p}}\", s.as_ptr())) must fail closed"
    );
}

#[test]
fn user_struct_named_arguments_still_triggers() {
    assert!(
        build_fmt_arguments_test(99, false),
        "non-stdlib struct with template/args fields must still fail closed"
    );
}

fn run_plan(items: Vec<(JsName, LinkItem, Func)>) -> StrProvenancePlan {
    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    for (name, item, func) in items {
        table.insert(name.clone(), item);
        funcs.insert(name, Ok(func));
    }
    analyze_plan_with_mode(
        &table,
        &funcs,
        &BTreeMap::new(),
        &[],
        StrProvenanceMode::Auto,
    )
}

fn run_region(items: Vec<(JsName, LinkItem, Func)>) -> FatStrRegion {
    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    for (name, item, func) in items {
        table.insert(name.clone(), item);
        funcs.insert(name, Ok(func));
    }
    compute_fat_region_with_mode(&FatRegionConfig {
        table: &table,
        funcs: &funcs,
        native_bodies: &BTreeMap::new(),
        vtables_index: &crate::lower::js::unsize::VtableIndex::new(),
        extra_roots: &[],
        native_string_enabled: true,
        fast_str_hooks_enabled: true,
        mode: StrProvenanceMode::Auto,
    })
}

#[test]
fn decoupled_str_prov_winnow_subslice_offset_does_not_observe_string() {
    let fb = FixtureBuilder::new();
    // Relative offset between two `&[u8]` slices derived from `&str` parameters (winnow pattern):
    // triggers `fat_str = true`, but does NOT observe owned `String` provenance.
    let func = make_func(
        99,
        1,
        vec![fb.ref_str_ty, fb.ref_str_ty],
        fb.usize_ty,
        vec![
            fb.ref_slice_u8_ty,
            fb.ref_slice_u8_ty,
            fb.ptr_u8_ty,
            fb.ptr_u8_ty,
            fb.usize_ty,
            fb.usize_ty,
            fb.usize_ty,
        ],
        vec![
            op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(0),
                    from: fb.ref_str_ty,
                    to: fb.ref_slice_u8_ty,
                },
            ),
            op(
                Some(3),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(1),
                    from: fb.ref_str_ty,
                    to: fb.ref_slice_u8_ty,
                },
            ),
            op(
                Some(4),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(2),
                    from: fb.ref_slice_u8_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(5),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(3),
                    from: fb.ref_slice_u8_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(6),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(4),
                    from: fb.ptr_u8_ty,
                    to: fb.usize_ty,
                },
            ),
            op(
                Some(7),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(5),
                    from: fb.ptr_u8_ty,
                    to: fb.usize_ty,
                },
            ),
            op(
                Some(8),
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: ValueId(7),
                    r: ValueId(6),
                    ty: fb.usize_ty,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(8))),
    );
    let plan = run_plan(vec![fb.make_item(
        "main",
        "user",
        99,
        1,
        Linkage::exported("main".into()),
        &[],
        func,
    )]);
    assert!(
        plan.is_fat(),
        "winnow-style relative subslice offset must enable fat_str"
    );
    assert!(
        !plan.string_provenance_observed(),
        "pure &str relative offset without String must keep string_provenance_observed = false"
    );
}

#[test]
fn decoupled_str_prov_string_as_ptr_and_ptr_eq_fail_closed() {
    // Case 1: `ptr::eq(s1.as_ptr(), s2.as_ptr())` on `&str` -> `string_provenance_observed = true`.
    let fb = FixtureBuilder::new();
    let ptr_eq_fn = make_func(
        99,
        1,
        vec![fb.ref_str_ty, fb.ref_str_ty],
        fb.bool_ty,
        vec![fb.ptr_u8_ty, fb.ptr_u8_ty, fb.bool_ty],
        vec![
            op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: fb.ref_str_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(3),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(1),
                    from: fb.ref_str_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(4),
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: ValueId(2),
                    r: ValueId(3),
                    ty: fb.ptr_u8_ty,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(4))),
    );
    let plan_eq = run_plan(vec![fb.make_item(
        "main",
        "user",
        99,
        1,
        Linkage::exported("main".into()),
        &[],
        ptr_eq_fn,
    )]);
    assert!(plan_eq.is_fat() && plan_eq.string_provenance_observed());

    // Case 2: `String` feeding relative `offset_from` -> `string_provenance_observed = true`.
    let mut fb2 = FixtureBuilder::new();
    let string_ty = TypeId(40);
    let ref_string_ty = TypeId(41);
    let mut s_desc = make_desc(
        40,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 40,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        Some(12),
        None,
        None,
        true,
    );
    s_desc.struct_meta_mut().unwrap().candidate = StructCandidate::String;
    fb2.interns.types.insert(s_desc);
    fb2.interns.types.insert(make_desc(
        41,
        TypeKind::Reference {
            pointee: string_ty,
            mutable: false,
        },
        Some(4),
        None,
        Some(PointerForm::Thin),
        false,
    ));
    let str_from_string = make_func(
        99,
        2,
        vec![ref_string_ty, fb2.ref_str_ty],
        fb2.usize_ty,
        vec![
            fb2.ref_slice_u8_ty,
            fb2.ref_slice_u8_ty,
            fb2.ptr_u8_ty,
            fb2.ptr_u8_ty,
            fb2.usize_ty,
            fb2.usize_ty,
            fb2.usize_ty,
        ],
        vec![
            op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(0),
                    from: ref_string_ty,
                    to: fb2.ref_slice_u8_ty,
                },
            ),
            op(
                Some(3),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(1),
                    from: fb2.ref_str_ty,
                    to: fb2.ref_slice_u8_ty,
                },
            ),
            op(
                Some(4),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(2),
                    from: fb2.ref_slice_u8_ty,
                    to: fb2.ptr_u8_ty,
                },
            ),
            op(
                Some(5),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(3),
                    from: fb2.ref_slice_u8_ty,
                    to: fb2.ptr_u8_ty,
                },
            ),
            op(
                Some(6),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(4),
                    from: fb2.ptr_u8_ty,
                    to: fb2.usize_ty,
                },
            ),
            op(
                Some(7),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(5),
                    from: fb2.ptr_u8_ty,
                    to: fb2.usize_ty,
                },
            ),
            op(
                Some(8),
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: ValueId(7),
                    r: ValueId(6),
                    ty: fb2.usize_ty,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(8))),
    );
    let plan_str = run_plan(vec![fb2.make_item(
        "main",
        "user",
        99,
        2,
        Linkage::exported("main".into()),
        &[],
        str_from_string,
    )]);
    assert!(
        plan_str.is_fat() && plan_str.string_provenance_observed(),
        "String-derived bytes reaching offset_from must fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "builds 4-function region graph fixture inline for both small clone and large exit cases"
)]
fn fat_region_isolates_single_str_entry_shared_clones_and_large_exit_adapters() {
    let build_graph = |shared_blocks: usize| -> FatStrRegion {
        let mut fb = FixtureBuilder::new();
        let parse_sym = fb.interns.intern_str("parse_entry");
        let trigger_sym = fb.interns.intern_str("winnow_trigger");
        let shared_sym = fb.interns.intern_str("shared_helper");

        // `main(s: &str) -> usize` (exported, stays in !R): calls `parse_entry(s)` and `shared_helper(s)`.
        let main_fn = make_func(
            99,
            1,
            vec![fb.ref_str_ty],
            fb.usize_ty,
            vec![fb.usize_ty, fb.usize_ty, fb.usize_ty],
            vec![
                op(
                    Some(1),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 99,
                                    local_hash: 2,
                                },
                                instantiation: 1,
                            },
                            link_name: parse_sym,
                        },
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                op(
                    Some(2),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 99,
                                    local_hash: 4,
                                },
                                instantiation: 1,
                            },
                            link_name: shared_sym,
                        },
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: ValueId(1),
                        r: ValueId(2),
                        ty: fb.usize_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(3))),
        );

        // `parse_entry(s: &str) -> usize` (single-&str entry boundary for R).
        let parse_fn = make_func(
            99,
            2,
            vec![fb.ref_str_ty],
            fb.usize_ty,
            vec![fb.usize_ty, fb.usize_ty, fb.usize_ty],
            vec![
                op(
                    Some(1),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 99,
                                    local_hash: 3,
                                },
                                instantiation: 1,
                            },
                            link_name: trigger_sym,
                        },
                        args: vec![ValueId(0), ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                op(
                    Some(2),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 99,
                                    local_hash: 4,
                                },
                                instantiation: 1,
                            },
                            link_name: shared_sym,
                        },
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: ValueId(1),
                        r: ValueId(2),
                        ty: fb.usize_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(3))),
        );

        // `winnow_trigger(a: &str, b: &str) -> usize` (relative subslice offset).
        let trigger_fn = make_func(
            99,
            3,
            vec![fb.ref_str_ty, fb.ref_str_ty],
            fb.usize_ty,
            vec![
                fb.ref_slice_u8_ty,
                fb.ref_slice_u8_ty,
                fb.ptr_u8_ty,
                fb.ptr_u8_ty,
                fb.usize_ty,
                fb.usize_ty,
                fb.usize_ty,
            ],
            vec![
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ref_slice_u8_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(1),
                        from: fb.ref_str_ty,
                        to: fb.ref_slice_u8_ty,
                    },
                ),
                op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: fb.ref_slice_u8_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(3),
                        from: fb.ref_slice_u8_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(6),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(4),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(7),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(5),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(8),
                    OpKind::Binary {
                        op: BinaryOp::Sub,
                        l: ValueId(7),
                        r: ValueId(6),
                        ty: fb.usize_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(8))),
        );

        // `shared_helper(s: &str) -> usize` with `shared_blocks` chained blocks.
        let mut blocks = IndexVec::new();
        for bi in 0..shared_blocks {
            let term = if bi + 1 < shared_blocks {
                RTerm::Goto(BlockTarget::bare(RBlockId((bi + 1) as u32)))
            } else {
                RTerm::Return(Some(ValueId(1)))
            };
            let plain_ops = if bi == 0 {
                vec![op(
                    Some(1),
                    OpKind::Unary {
                        op: mires_object::jir::semantic::UnaryOp::PtrMetadata,
                        v: ValueId(0),
                        ty: fb.ref_str_ty,
                    },
                )]
            } else {
                Vec::new()
            };
            blocks.push(RBlock {
                params: if bi == 0 {
                    vec![ValueId(0)]
                } else {
                    Vec::new()
                },
                plain_ops,
                term,
            });
        }
        let shared_fn = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 99,
                    local_hash: 4,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![fb.ref_str_ty],
                result: fb.usize_ty,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                ValueDef {
                    ty: fb.ref_str_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: fb.usize_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
            ]),
            blocks,
        };

        run_region(vec![
            fb.make_item(
                "main",
                "user",
                99,
                1,
                Linkage::exported("main".into()),
                &["parse_entry", "shared_helper"],
                main_fn,
            ),
            fb.make_item(
                "parse_entry",
                "user",
                99,
                2,
                Linkage::internal(),
                &["winnow_trigger", "shared_helper"],
                parse_fn,
            ),
            fb.make_item(
                "winnow_trigger",
                "user",
                99,
                3,
                Linkage::internal(),
                &[],
                trigger_fn,
            ),
            fb.make_item(
                "shared_helper",
                "user",
                99,
                4,
                Linkage::internal(),
                &[],
                shared_fn,
            ),
        ])
    };

    // Small shared downward helper (< 24 blocks) -> cloned into `shared_clones`.
    let small = build_graph(2);
    let small = small.active().expect("region partitioning must succeed");
    assert!(small.fat_only.contains(&JsName::new("parse_entry".into())));
    assert!(small
        .fat_only
        .contains(&JsName::new("winnow_trigger".into())));
    assert!(!small.fat_only.contains(&JsName::new("main".into())));
    assert_eq!(
        small
            .entry_str_params
            .get(&JsName::new("parse_entry".into())),
        Some(&0)
    );
    assert!(small
        .shared_clones
        .contains(&JsName::new("shared_helper".into())));
    assert!(small.exit_str_params.is_empty());

    // Large shared downward helper (>= 24 blocks) -> routed through `$f2b` exit adapter.
    let large = build_graph(26);
    let large = large
        .active()
        .expect("region partitioning with exit adapter must succeed");
    assert!(
        large.shared_clones.is_empty(),
        "large shared single-&str callee must use exit adapter rather than cloning"
    );
    assert_eq!(
        large
            .exit_str_params
            .get(&JsName::new("shared_helper".into())),
        Some(&0)
    );
}

#[test]
fn fat_region_ty_may_carry_str_excludes_owned_arc_str_and_fails_closed_on_exported_trigger() {
    let mut fb = FixtureBuilder::new();
    let str_ty = TypeId(4);
    let box_str_ty = TypeId(45);
    let arc_name = fb.interns.intern_str("Arc");
    fb.interns.types.insert(make_desc(
        45,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 45,
            },
            args: vec![str_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: arc_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: fb.ptr_str_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        Some(8),
        None,
        None,
        true,
    ));
    assert!(
        !ty_may_carry_str(&fb.interns.types, box_str_ty),
        "Arc<str>/Box<str> (raw *const str, not &str) must not poison region boundary checks"
    );
    assert!(ty_may_carry_str(&fb.interns.types, fb.ref_str_ty));

    // Exporting the trigger function directly leaves zero functions in !R -> must fail closed.
    let exported_trigger = make_func(
        99,
        1,
        vec![fb.ref_str_ty, fb.ref_str_ty],
        fb.usize_ty,
        vec![
            fb.ptr_u8_ty,
            fb.ptr_u8_ty,
            fb.usize_ty,
            fb.usize_ty,
            fb.usize_ty,
        ],
        vec![
            op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: fb.ref_str_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(3),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(1),
                    from: fb.ref_str_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(4),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(2),
                    from: fb.ptr_u8_ty,
                    to: fb.usize_ty,
                },
            ),
            op(
                Some(5),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(3),
                    from: fb.ptr_u8_ty,
                    to: fb.usize_ty,
                },
            ),
            op(
                Some(6),
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: ValueId(5),
                    r: ValueId(4),
                    ty: fb.usize_ty,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(6))),
    );
    let region = run_region(vec![fb.make_item(
        "main",
        "user",
        99,
        1,
        Linkage::exported("main".into()),
        &[],
        exported_trigger,
    )]);
    assert!(!region.is_enabled(), "exported trigger must fail closed");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "self-contained fixture constructing functions, types, and vtable for inlined-unsize region test"
)]
fn fat_region_follows_inlined_unsize_vtable_and_fails_closed_on_declined_method() {
    let mut fb = FixtureBuilder::new();
    let trait_def = DefinitionId {
        crate_id: 1,
        local_hash: 700,
    };
    let dyn_write_ty = TypeId(70);
    let ref_mut_buf_ty = TypeId(71);
    let ref_mut_dyn_ty = TypeId(72);
    fb.interns.types.insert(make_desc(
        70,
        TypeKind::Dynamic {
            principal: Some(trait_def),
            auto: Vec::new(),
        },
        None,
        None,
        None,
        true,
    ));
    fb.interns.types.insert(make_desc(
        71,
        TypeKind::Reference {
            pointee: fb.user_struct_ty,
            mutable: true,
        },
        Some(4),
        None,
        Some(PointerForm::Thin),
        false,
    ));
    fb.interns.types.insert(make_desc(
        72,
        TypeKind::Reference {
            pointee: dyn_write_ty,
            mutable: true,
        },
        Some(8),
        None,
        Some(PointerForm::FatDyn),
        false,
    ));

    let entry_sym = fb.interns.intern_str("fat_entry");
    let write_str_sym = fb.interns.intern_str("buf_write_str");
    let push_str_sym = fb.interns.intern_str("buf_push_str");
    let lit_sym = fb.interns.intern_str("hello");
    let vtable_name = JsName::new("vtable$user$Buf$Write$h1".to_owned());

    // Exported `main(buf: &mut Buf) -> usize` (stays in !R) calls `fat_entry(buf)`.
    let main_fn = make_func(
        99,
        1,
        vec![ref_mut_buf_ty],
        fb.usize_ty,
        vec![fb.usize_ty],
        vec![op(
            Some(1),
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 99,
                            local_hash: 2,
                        },
                        instantiation: 1,
                    },
                    link_name: entry_sym,
                },
                args: vec![ValueId(0)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        )],
        RTerm::Return(Some(ValueId(1))),
    );

    // `fat_entry(buf: &mut Buf) -> usize`:
    // 1) triggers `fat_str` via an internal `&str` literal's ptr address sub, AND
    // 2) contains an inlined `CastKind::PointerCoercion` (&mut Buf -> &mut dyn Write),
    //    with EMPTY pre-inline `item.refs` (simulating Phase O inlining `Write::write_fmt`).
    let fat_entry_fn = make_func(
        99,
        2,
        vec![ref_mut_buf_ty],
        fb.usize_ty,
        vec![
            fb.ref_str_ty,
            fb.ptr_u8_ty,
            fb.usize_ty,
            fb.usize_ty,
            ref_mut_dyn_ty,
        ],
        vec![
            op(Some(1), OpKind::Const(ConstTree::Str(lit_sym))),
            op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(1),
                    from: fb.ref_str_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(3),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(2),
                    from: fb.ptr_u8_ty,
                    to: fb.usize_ty,
                },
            ),
            op(
                Some(4),
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: ValueId(3),
                    r: ValueId(3),
                    ty: fb.usize_ty,
                },
            ),
            op(
                Some(5),
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: ValueId(0),
                    from: ref_mut_buf_ty,
                    to: ref_mut_dyn_ty,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(4))),
    );

    // Vtable method `buf_write_str(&mut Buf, &str)` calls `buf_push_str(&mut Buf, &str)`.
    let write_str_fn = make_func(
        99,
        3,
        vec![ref_mut_buf_ty, fb.ref_str_ty],
        fb.unit_ty,
        vec![fb.unit_ty],
        vec![op(
            Some(2),
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 99,
                            local_hash: 4,
                        },
                        instantiation: 1,
                    },
                    link_name: push_str_sym,
                },
                args: vec![ValueId(0), ValueId(1)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        )],
        RTerm::Return(None),
    );
    let push_str_fn = make_func(
        99,
        4,
        vec![ref_mut_buf_ty, fb.ref_str_ty],
        fb.unit_ty,
        vec![],
        vec![],
        RTerm::Return(None),
    );

    // Vtable item referencing `buf_write_str`.
    let mut vt_refs = BTreeSet::new();
    vt_refs.insert(JsName::new("buf_write_str".to_owned()));
    let vt_body = Body::Vtable(VtableBody {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 5,
            },
            instantiation: 1,
        },
        concrete: fb.user_struct_ty,
        trait_ref: Some(trait_def),
        drop_in_place: None,
        size: 8,
        align: std::num::NonZeroU64::new(8).unwrap(),
        methods: vec![VtableMethod::Method(
            mires_object::jir::semantic::DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 99,
                        local_hash: 3,
                    },
                    instantiation: 1,
                },
                link_name: write_str_sym,
            },
        )],
    });
    let vt_jir = LinkJir::from_decoded(
        crate::jir::summary::ItemSummary::synthetic_available(
            vtable_name.clone(),
            Some(vt_body.item()),
        )
        .with_kind(ItemKind::Vtable),
        vt_body,
        crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
        std::sync::Arc::new(fb.interns.clone()),
    );
    let vt_item = LinkItem {
        name: vtable_name.clone(),
        kind: ItemKind::Vtable,
        js: String::new(),
        refs: vt_refs,
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: vtable_name.as_str().to_owned(),
        crate_name: "user".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: OptimizationInfo::default(),
        allocator_provider: AllocatorProvider::Default,
        jir: vt_jir,
    };

    let mut vtables = crate::lower::js::unsize::VtableIndex::new();
    vtables.insert(
        (fb.user_struct_ty, Some(trait_def)),
        vtable_name.as_str().to_owned(),
    );

    let (main_k, main_item, main_f) = fb.make_item(
        "main",
        "user",
        99,
        1,
        Linkage::exported("main".into()),
        &["fat_entry"],
        main_fn,
    );
    // Deliberately pass `&[]` for `fat_entry`'s pre-inline `item.refs` so the vtable is
    // ONLY discoverable through `OpKind::Cast { PointerCoercion }`.
    let (entry_k, entry_item, entry_f) = fb.make_item(
        "fat_entry",
        "user",
        99,
        2,
        Linkage::internal(),
        &[],
        fat_entry_fn,
    );
    let (write_k, write_item, write_f) = fb.make_item(
        "buf_write_str",
        "user",
        99,
        3,
        Linkage::internal(),
        &["buf_push_str"],
        write_str_fn,
    );
    let (push_k, push_item, push_f) = fb.make_item(
        "buf_push_str",
        "user",
        99,
        4,
        Linkage::internal(),
        &[],
        push_str_fn,
    );

    let mut table = BTreeMap::new();
    table.insert(main_k.clone(), main_item);
    table.insert(entry_k.clone(), entry_item);
    table.insert(write_k.clone(), write_item);
    table.insert(push_k.clone(), push_item);
    table.insert(vtable_name.clone(), vt_item);

    let mut funcs = BTreeMap::new();
    funcs.insert(main_k, Ok(main_f));
    funcs.insert(entry_k, Ok(entry_f));
    funcs.insert(write_k.clone(), Ok(write_f));
    funcs.insert(push_k.clone(), Ok(push_f));

    let region = compute_fat_region_with_mode(&FatRegionConfig {
        table: &table,
        funcs: &funcs,
        native_bodies: &BTreeMap::new(),
        vtables_index: &vtables,
        extra_roots: &[],
        native_string_enabled: false,
        fast_str_hooks_enabled: true,
        mode: StrProvenanceMode::Auto,
    });
    let region = region
        .active()
        .expect("region should activate around fat_entry");
    assert!(
        region.fat_only_vtables.contains(&vtable_name),
        "inlined unsize vtable must enter fat_only_vtables"
    );
    assert!(
        region.fat_only.contains(&write_k),
        "vtable write_str method must enter fat_only"
    );
    assert!(
        region.fat_only.contains(&push_k),
        "transitive callee buf_push_str must enter fat_only instead of staying in !R"
    );

    // If the `&str`-carrying vtable method is missing from `funcs` (e.g. declined),
    // region partitioning must fail closed instead of leaving a fat->bstr vtable mismatch.
    funcs.remove(&write_k);
    let declined_region = compute_fat_region_with_mode(&FatRegionConfig {
        table: &table,
        funcs: &funcs,
        native_bodies: &BTreeMap::new(),
        vtables_index: &vtables,
        extra_roots: &[],
        native_string_enabled: false,
        fast_str_hooks_enabled: true,
        mode: StrProvenanceMode::Auto,
    });
    assert!(
        !declined_region.is_enabled(),
        "vtable with unmanaged &str method must fail closed"
    );
}

#[test]
fn region_fails_closed_when_bstr_static_transitively_references_fat_str_static() {
    // `!R` (`main`) references `OUTER_STATIC` whose initializer points to `INNER_STR_STATIC`
    // (carrying `&str`). `R` (`fat_entry`) directly references `INNER_STR_STATIC`. Transitive
    // `!R` static closure must detect that `INNER_STR_STATIC` is shared between `R` and `!R`
    // and fail closed instead of emitting `INNER_STR_STATIC` as a fat-slice object for `!R`.
    let run_case = |outer_refs_inner: bool| -> FatStrRegion {
        let mut fb = FixtureBuilder::new();
        let ref_inner_ty = TypeId(401);
        fb.interns.types.insert(make_desc(
            401,
            TypeKind::Reference {
                pointee: fb.ref_str_ty,
                mutable: false,
            },
            Some(4),
            None,
            Some(PointerForm::Thin),
            false,
        ));

        let inner_name = JsName::new("INNER_STR_STATIC".to_owned());
        let outer_name = JsName::new("OUTER_STATIC".to_owned());
        let inner_sym = fb.interns.intern_str(inner_name.as_str());
        let outer_sym = fb.interns.intern_str(outer_name.as_str());
        let entry_sym = fb.interns.intern_str("fat_entry");
        let shared_sym = fb.interns.intern_str("shared");
        let inner_def = DefinitionId {
            crate_id: 99,
            local_hash: 10,
        };
        let outer_def = DefinitionId {
            crate_id: 99,
            local_hash: 11,
        };

        // `fat_entry() -> usize`: observes `&str` pointer provenance via sub AND reads
        // `INNER_STR_STATIC`.
        let fat_entry_fn = make_func(
            99,
            2,
            vec![],
            fb.usize_ty,
            vec![fb.ref_str_ty, fb.ptr_u8_ty, fb.usize_ty, fb.usize_ty],
            vec![
                op(
                    Some(0),
                    OpKind::Const(ConstTree::Global {
                        target: GlobalReference::Static(StaticRef {
                            definition: inner_def,
                            link_name: inner_sym,
                        }),
                        offset: 0,
                    }),
                ),
                op(
                    Some(1),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: fb.ref_str_ty,
                        to: fb.ptr_u8_ty,
                    },
                ),
                op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(1),
                        from: fb.ptr_u8_ty,
                        to: fb.usize_ty,
                    },
                ),
                op(
                    Some(3),
                    OpKind::Binary {
                        op: BinaryOp::Sub,
                        l: ValueId(2),
                        r: ValueId(2),
                        ty: fb.usize_ty,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(3))),
        );

        // Exported `main() -> usize` (stays in !R): reads `OUTER_STATIC` and calls `fat_entry`.
        let main_fn = make_func(
            99,
            1,
            vec![],
            fb.usize_ty,
            vec![ref_inner_ty, fb.usize_ty],
            vec![
                op(
                    Some(0),
                    OpKind::Const(ConstTree::Global {
                        target: GlobalReference::Static(StaticRef {
                            definition: outer_def,
                            link_name: outer_sym,
                        }),
                        offset: 0,
                    }),
                ),
                op(
                    Some(1),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 99,
                                    local_hash: 2,
                                },
                                instantiation: 1,
                            },
                            link_name: entry_sym,
                        },
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            RTerm::Return(Some(ValueId(1))),
        );

        let make_static_item = |name: &JsName,
                                def: DefinitionId,
                                ty: TypeId,
                                init: ConstTree,
                                refs: &[&str],
                                interns: &Interns|
         -> LinkItem {
            let body = Body::Static(StaticBody {
                item: ItemId {
                    definition: def,
                    instantiation: 1,
                },
                ty,
                mutable: false,
                init,
            });
            let jir = LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    name.clone(),
                    Some(body.item()),
                )
                .with_kind(ItemKind::Static),
                body,
                crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
                std::sync::Arc::new(interns.clone()),
            );
            LinkItem {
                name: name.clone(),
                kind: ItemKind::Static,
                js: String::new(),
                refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: name.as_str().to_owned(),
                crate_name: "user".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Default,
                jir,
            }
        };

        let inner_item = make_static_item(
            &inner_name,
            inner_def,
            fb.ref_str_ty,
            ConstTree::Str(shared_sym),
            &[],
            &fb.interns,
        );
        let outer_item = if outer_refs_inner {
            make_static_item(
                &outer_name,
                outer_def,
                ref_inner_ty,
                ConstTree::Global {
                    target: GlobalReference::Static(StaticRef {
                        definition: inner_def,
                        link_name: inner_sym,
                    }),
                    offset: 0,
                },
                &["INNER_STR_STATIC"],
                &fb.interns,
            )
        } else {
            make_static_item(
                &outer_name,
                outer_def,
                fb.unit_ty,
                ConstTree::Unit,
                &[],
                &fb.interns,
            )
        };

        let (main_k, main_item, main_f) = fb.make_item(
            "main",
            "user",
            99,
            1,
            Linkage::exported("main".into()),
            &["fat_entry", "OUTER_STATIC"],
            main_fn,
        );
        let (entry_k, entry_item, entry_f) = fb.make_item(
            "fat_entry",
            "user",
            99,
            2,
            Linkage::internal(),
            &["INNER_STR_STATIC"],
            fat_entry_fn,
        );

        let mut table = BTreeMap::new();
        table.insert(main_k.clone(), main_item);
        table.insert(entry_k.clone(), entry_item);
        table.insert(inner_name, inner_item);
        table.insert(outer_name, outer_item);

        let mut funcs = BTreeMap::new();
        funcs.insert(main_k, Ok(main_f));
        funcs.insert(entry_k, Ok(entry_f));

        compute_fat_region_with_mode(&FatRegionConfig {
            table: &table,
            funcs: &funcs,
            native_bodies: &BTreeMap::new(),
            vtables_index: &crate::lower::js::unsize::VtableIndex::new(),
            extra_roots: &[],
            native_string_enabled: false,
            fast_str_hooks_enabled: true,
            mode: StrProvenanceMode::Auto,
        })
    };

    assert!(
        run_case(false).is_enabled(),
        "control case: disjoint statics should keep fat region enabled"
    );
    assert!(
        !run_case(true).is_enabled(),
        "shared `&str` static reached transitively through `!R` outer static must fail closed"
    );
}

#[test]
fn shared_clone_callee_propagates_transitively_into_shared_clones() {
    // Regression test for the `DebugTuple` region-leak bug (`coretests::result::test_fmt_default`):
    // When `!R` (`main`) calls `shared_mid` (which is also called from `R_up` `fat_entry`, so
    // `shared_mid` enters `shared_clones` with its original copy remaining in `!R`), any
    // `R \ R_up` callee `shared_leaf` reachable only from `shared_mid` is transitively
    // reachable from `!R` and MUST also be classified into `shared_clones` rather than
    // `fat_only`.
    let mut fb = FixtureBuilder::new();
    let entry_sym = fb.interns.intern_str("fat_entry");
    let mid_sym = fb.interns.intern_str("shared_mid");
    let leaf_sym = fb.interns.intern_str("shared_leaf");
    let lit_sym = fb.interns.intern_str("hello");

    // Exported `main()` (!R) calls both `fat_entry()` and `shared_mid("hello")`.
    let main_fn = make_func(
        99,
        1,
        vec![],
        fb.usize_ty,
        vec![fb.usize_ty, fb.ref_str_ty, fb.unit_ty],
        vec![
            op(
                Some(0),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 99,
                                local_hash: 2,
                            },
                            instantiation: 1,
                        },
                        link_name: entry_sym,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
            op(Some(1), OpKind::Const(ConstTree::Str(lit_sym))),
            op(
                Some(2),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 99,
                                local_hash: 3,
                            },
                            instantiation: 1,
                        },
                        link_name: mid_sym,
                    },
                    args: vec![ValueId(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(0))),
    );

    // `fat_entry()` is in `R_up` (triggers fat_str via ptr sub) and calls `shared_mid("hello")`.
    let fat_entry_fn = make_func(
        99,
        2,
        vec![],
        fb.usize_ty,
        vec![
            fb.ref_str_ty,
            fb.ptr_u8_ty,
            fb.usize_ty,
            fb.usize_ty,
            fb.unit_ty,
        ],
        vec![
            op(Some(0), OpKind::Const(ConstTree::Str(lit_sym))),
            op(
                Some(1),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: fb.ref_str_ty,
                    to: fb.ptr_u8_ty,
                },
            ),
            op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(1),
                    from: fb.ptr_u8_ty,
                    to: fb.usize_ty,
                },
            ),
            op(
                Some(3),
                OpKind::Binary {
                    op: BinaryOp::Sub,
                    l: ValueId(2),
                    r: ValueId(2),
                    ty: fb.usize_ty,
                },
            ),
            op(
                Some(4),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 99,
                                local_hash: 3,
                            },
                            instantiation: 1,
                        },
                        link_name: mid_sym,
                    },
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(3))),
    );

    // `shared_mid(&str)` is called from both `main` (!R) and `fat_entry` (R_up), and calls
    // `shared_leaf(&str)` (which has NO direct caller in pure !R).
    let shared_mid_fn = make_func(
        99,
        3,
        vec![fb.ref_str_ty],
        fb.unit_ty,
        vec![fb.unit_ty],
        vec![op(
            Some(1),
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 99,
                            local_hash: 4,
                        },
                        instantiation: 1,
                    },
                    link_name: leaf_sym,
                },
                args: vec![ValueId(0)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        )],
        RTerm::Return(None),
    );

    let shared_leaf_fn = make_func(
        99,
        4,
        vec![fb.ref_str_ty],
        fb.unit_ty,
        vec![],
        vec![],
        RTerm::Return(None),
    );

    let (main_k, main_item, main_f) = fb.make_item(
        "main",
        "user",
        99,
        1,
        Linkage::exported("main".into()),
        &["fat_entry", "shared_mid"],
        main_fn,
    );
    let (entry_k, entry_item, entry_f) = fb.make_item(
        "fat_entry",
        "user",
        99,
        2,
        Linkage::internal(),
        &["shared_mid"],
        fat_entry_fn,
    );
    let (mid_k, mid_item, mid_f) = fb.make_item(
        "shared_mid",
        "user",
        99,
        3,
        Linkage::internal(),
        &["shared_leaf"],
        shared_mid_fn,
    );
    let (leaf_k, leaf_item, leaf_f) = fb.make_item(
        "shared_leaf",
        "user",
        99,
        4,
        Linkage::internal(),
        &[],
        shared_leaf_fn,
    );

    let mut table = BTreeMap::new();
    table.insert(main_k.clone(), main_item);
    table.insert(entry_k.clone(), entry_item);
    table.insert(mid_k.clone(), mid_item);
    table.insert(leaf_k.clone(), leaf_item);

    let mut funcs = BTreeMap::new();
    funcs.insert(main_k, Ok(main_f));
    funcs.insert(entry_k.clone(), Ok(entry_f));
    funcs.insert(mid_k.clone(), Ok(mid_f));
    funcs.insert(leaf_k.clone(), Ok(leaf_f));

    let region = compute_fat_region_with_mode(&FatRegionConfig {
        table: &table,
        funcs: &funcs,
        native_bodies: &BTreeMap::new(),
        vtables_index: &crate::lower::js::unsize::VtableIndex::new(),
        extra_roots: &[],
        native_string_enabled: false,
        fast_str_hooks_enabled: true,
        mode: StrProvenanceMode::Auto,
    });
    let region = region
        .active()
        .expect("region should activate around fat_entry");
    assert!(region.fat_only.contains(&entry_k));
    assert!(
        region.shared_clones.contains(&mid_k),
        "shared_mid must be in shared_clones"
    );
    assert!(
        region.shared_clones.contains(&leaf_k),
        "shared_leaf (called only by shared_mid) must transitively enter shared_clones"
    );
    assert!(
        !region.fat_only.contains(&leaf_k),
        "shared_leaf must NOT be misclassified as fat_only"
    );
}

#[test]
fn byte_loop_str_subslice_triggers_fat_decoupled_and_non_loop_stays_primitive() {
    use mires_object::jir::semantic::StandardOperation;

    let mut fb = FixtureBuilder::new();
    let str_slice_name = fb.interns.intern_str("str_slice_unchecked");

    // 1. Non-stdlib function with a loop-carried `&str` subslice feeding `&str -> &[u8]` across
    //    the loop back-edge -> must trigger `FatDecoupled` (keeping `NativeString` enabled!).
    let loop_fn = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 1,
            },
            instantiation: 1,
        },
        sig: Signature {
            abi: AbiSignature::default(),
            arguments: vec![fb.ref_str_ty],
            result: fb.ref_str_ty,
        },
        values: IndexVec::from(vec![
            val_def(fb.ref_str_ty),      // v0: entry param
            val_def(fb.ref_str_ty),      // v1: loop header block param
            val_def(fb.ref_slice_u8_ty), // v2: v1.as_bytes()
            val_def(fb.ref_str_ty),      // v3: &[u8] -> &str subslice fed back to v1
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![
            RBlock {
                params: vec![ValueId(0)],
                plain_ops: Vec::new(),
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: vec![ValueId(0)],
                }),
            },
            RBlock {
                params: vec![ValueId(1)],
                plain_ops: vec![
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(1),
                            from: fb.ref_str_ty,
                            to: fb.ref_slice_u8_ty,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(2),
                            from: fb.ref_slice_u8_ty,
                            to: fb.ref_str_ty,
                        },
                    ),
                ],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: vec![ValueId(3)],
                }),
            },
        ]),
    };
    let loop_item = fb.make_item(
        "scan_loop",
        "user",
        99,
        1,
        Linkage::exported(JsName::from("scan_loop")),
        &[],
        loop_fn,
    );
    let plan = run_plan(vec![loop_item]);
    assert!(
        matches!(plan, StrProvenancePlan::FatDecoupled { .. }),
        "loop-carried &str -> &[u8] + subslice must trigger FatDecoupled, got {plan:?}"
    );
    assert!(!plan.string_provenance_observed());

    // 2. Acyclic function doing `&str -> &[u8]` + `&str` subslice without a loop stays Primitive.
    let acyclic_fn = make_func(
        99,
        2,
        vec![fb.ref_str_ty],
        fb.ref_str_ty,
        vec![fb.ref_slice_u8_ty, fb.ref_str_ty],
        vec![
            op(
                Some(1),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(0),
                    from: fb.ref_str_ty,
                    to: fb.ref_slice_u8_ty,
                },
            ),
            op(
                Some(2),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 99,
                            },
                            instantiation: 1,
                        },
                        link_name: str_slice_name,
                    },
                    args: vec![ValueId(0)],
                    semantic: CallSemantic::Standard(StandardOperation::StrSliceUnchecked),
                    track_caller: CallerLocation::None,
                },
            ),
        ],
        RTerm::Return(Some(ValueId(2))),
    );
    let acyclic_item = fb.make_item(
        "scan_once",
        "user",
        99,
        2,
        Linkage::exported(JsName::from("scan_once")),
        &[],
        acyclic_fn,
    );
    let plan_acyclic = run_plan(vec![acyclic_item]);
    assert_eq!(plan_acyclic, StrProvenancePlan::Primitive);
}

#[test]
fn non_loop_carried_str_subslice_loops_stay_primitive() {
    let fb = FixtureBuilder::new();

    // Loop-invariant `&str` with `as_bytes()` + same-iteration `&[u8] -> &str` subslice
    // (even calling `as_bytes()` on that non-loop-carried fragment, as in
    // `format_escaped_str_contents` / `parse_line_col`) must stay `Primitive`.
    let non_carried_fn = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 10,
            },
            instantiation: 1,
        },
        sig: Signature {
            abi: AbiSignature::default(),
            arguments: vec![fb.ref_str_ty],
            result: fb.unit_ty,
        },
        values: IndexVec::from(vec![
            val_def(fb.ref_str_ty),      // v0: loop-invariant input &str
            val_def(fb.ref_slice_u8_ty), // v1: v0.as_bytes()
            val_def(fb.ref_str_ty),      // v2: same-iteration subslice (&[u8] -> &str)
            val_def(fb.ref_slice_u8_ty), // v3: v2.as_bytes() (same iteration only!)
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![
            RBlock {
                params: vec![ValueId(0)],
                plain_ops: Vec::new(),
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: Vec::new(),
                }),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![
                    op(
                        Some(1),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(0),
                            from: fb.ref_str_ty,
                            to: fb.ref_slice_u8_ty,
                        },
                    ),
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(1),
                            from: fb.ref_slice_u8_ty,
                            to: fb.ref_str_ty,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(2),
                            from: fb.ref_str_ty,
                            to: fb.ref_slice_u8_ty,
                        },
                    ),
                ],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: Vec::new(),
                }),
            },
        ]),
    };
    let item1 = fb.make_item(
        "non_carried_loop",
        "user",
        99,
        10,
        Linkage::exported(JsName::from("non_carried_loop")),
        &[],
        non_carried_fn,
    );
    assert_eq!(
        run_plan(vec![item1]),
        StrProvenancePlan::Primitive,
        "loop-invariant &str + same-iteration subslice->as_bytes must stay Primitive"
    );
}

#[test]
fn lines_like_diamond_merge_and_same_iter_cell_stay_primitive() {
    use mires_object::jir::semantic::StandardOperation;

    let mut fb = FixtureBuilder::new();
    let str_slice_name = fb.interns.intern_str("str_slice_unchecked");
    let str_strip_name = fb.interns.intern_str("str_strip_suffix");

    // `lines()` / `emit_literal_block` shape: loop-invariant `haystack` with `as_bytes()`,
    // loop-produced `line` subslice stored in a same-iteration temporary `Cell`, merged across
    // an intra-loop `if/else` diamond phi (`line.strip_suffix('\r').unwrap_or(line)`), then
    // passed to `as_bytes()` without crossing the loop back-edge -> must stay `Primitive`.
    let lines_like_fn = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 11,
            },
            instantiation: 1,
        },
        sig: Signature {
            abi: AbiSignature::default(),
            arguments: vec![fb.ref_str_ty, fb.bool_ty],
            result: fb.unit_ty,
        },
        values: IndexVec::from(vec![
            val_def(fb.ref_str_ty),      // v0: loop-invariant haystack
            val_def(fb.bool_ty),         // v1: branch condition
            val_def(fb.ref_slice_u8_ty), // v2: haystack.as_bytes()
            val_def(fb.ref_str_ty),      // v3: line = &haystack[start..end]
            val_def(fb.ref_str_ty),      // v4: CellLoad(c0) in same iteration
            val_def(fb.ref_str_ty),      // v5: stripped = line.strip_suffix(...)
            val_def(fb.ref_str_ty),      // v6: bb_merge forward diamond block param
            val_def(fb.ref_slice_u8_ty), // v7: final_line.as_bytes()
        ]),
        cells: IndexVec::from(vec![CellDef {
            ty: fb.ref_str_ty,
            boxed: false,
            origin: OriginId(0),
        }]),
        blocks: IndexVec::from(vec![
            // bb0: entry
            RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![op(None, OpKind::CellAlloc(CellId(0)))],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: Vec::new(),
                }),
            },
            // bb1: loop header
            RBlock {
                params: Vec::new(),
                plain_ops: vec![
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(0),
                            from: fb.ref_str_ty,
                            to: fb.ref_slice_u8_ty,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 99,
                                    },
                                    instantiation: 1,
                                },
                                link_name: str_slice_name,
                            },
                            args: vec![ValueId(0)],
                            semantic: CallSemantic::Standard(StandardOperation::StrSliceUnchecked),
                            track_caller: CallerLocation::None,
                        },
                    ),
                    // Same-iteration temporary Cell: overwritten BEFORE read each iteration.
                    op(
                        None,
                        OpKind::CellStore {
                            cell: CellId(0),
                            v: ValueId(3),
                        },
                    ),
                    op(Some(4), OpKind::CellLoad(CellId(0))),
                ],
                term: RTerm::Switch {
                    scrut: ValueId(1),
                    scrut_ty: fb.bool_ty,
                    cases: vec![SwitchCase::new(
                        1,
                        BlockTarget {
                            block: RBlockId(2),
                            args: Vec::new(),
                        },
                    )],
                    default: BlockTarget {
                        block: RBlockId(3),
                        args: Vec::new(),
                    },
                },
            },
            // bb2: then-branch strips suffix and merges forward to bb4
            RBlock {
                params: Vec::new(),
                plain_ops: vec![op(
                    Some(5),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 100,
                                },
                                instantiation: 1,
                            },
                            link_name: str_strip_name,
                        },
                        args: vec![ValueId(4)],
                        semantic: CallSemantic::Standard(StandardOperation::StrStripSuffix),
                        track_caller: CallerLocation::None,
                    },
                )],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(4),
                    args: vec![ValueId(5)],
                }),
            },
            // bb3: else-branch passes unstripped line forward to bb4
            RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(4),
                    args: vec![ValueId(4)],
                }),
            },
            // bb4: forward diamond merge -> as_bytes(), then back-edge to bb1 with no &str args
            RBlock {
                params: vec![ValueId(6)],
                plain_ops: vec![op(
                    Some(7),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(6),
                        from: fb.ref_str_ty,
                        to: fb.ref_slice_u8_ty,
                    },
                )],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: Vec::new(),
                }),
            },
        ]),
    };
    let item2 = fb.make_item(
        "lines_like_loop",
        "user",
        99,
        11,
        Linkage::exported(JsName::from("lines_like_loop")),
        &[],
        lines_like_fn,
    );
    assert_eq!(
        run_plan(vec![item2]),
        StrProvenancePlan::Primitive,
        "lines()-like diamond merge + same-iteration cell must stay Primitive"
    );
}

#[test]
fn disjoint_subslice_and_as_bytes_loops_stay_primitive() {
    use mires_object::jir::semantic::StandardOperation;

    let mut fb = FixtureBuilder::new();
    let str_slice_name = fb.interns.intern_str("str_slice_unchecked");

    // Two disjoint sequential loops: loop 1 advances a loop-carried `&str` without
    // `as_bytes()`, then loop 2 calls `as_bytes()` on that post-loop-1 invariant `&str` ->
    // must stay `Primitive`.
    let disjoint_loops_fn = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 12,
            },
            instantiation: 1,
        },
        sig: Signature {
            abi: AbiSignature::default(),
            arguments: vec![fb.ref_str_ty, fb.bool_ty],
            result: fb.unit_ty,
        },
        values: IndexVec::from(vec![
            val_def(fb.ref_str_ty),      // v0: input
            val_def(fb.bool_ty),         // v1: loop1 cond
            val_def(fb.ref_str_ty),      // v2: loop1 header param
            val_def(fb.ref_str_ty),      // v3: loop1 subslice
            val_def(fb.ref_slice_u8_ty), // v4: loop2 invariant as_bytes(v2)
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![
            RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: Vec::new(),
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: vec![ValueId(0)],
                }),
            },
            // bb1: loop 1 (subslice only, no as_bytes)
            RBlock {
                params: vec![ValueId(2)],
                plain_ops: vec![op(
                    Some(3),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 99,
                                },
                                instantiation: 1,
                            },
                            link_name: str_slice_name,
                        },
                        args: vec![ValueId(2)],
                        semantic: CallSemantic::Standard(StandardOperation::StrSliceUnchecked),
                        track_caller: CallerLocation::None,
                    },
                )],
                term: RTerm::Switch {
                    scrut: ValueId(1),
                    scrut_ty: fb.bool_ty,
                    cases: vec![SwitchCase::new(
                        1,
                        BlockTarget {
                            block: RBlockId(1),
                            args: vec![ValueId(3)],
                        },
                    )],
                    default: BlockTarget {
                        block: RBlockId(2),
                        args: Vec::new(),
                    },
                },
            },
            // bb2: loop 2 (invariant v2.as_bytes(), no subslice)
            RBlock {
                params: Vec::new(),
                plain_ops: vec![op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(2),
                        from: fb.ref_str_ty,
                        to: fb.ref_slice_u8_ty,
                    },
                )],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(2),
                    args: Vec::new(),
                }),
            },
        ]),
    };
    let item3 = fb.make_item(
        "disjoint_loops",
        "user",
        99,
        12,
        Linkage::exported(JsName::from("disjoint_loops")),
        &[],
        disjoint_loops_fn,
    );
    assert_eq!(
        run_plan(vec![item3]),
        StrProvenancePlan::Primitive,
        "separate subslice loop followed by invariant as_bytes loop must stay Primitive"
    );
}

#[test]
fn loop_carried_cell_and_mut_ref_str_subslice_trigger_fat_decoupled() {
    use mires_object::jir::semantic::StandardOperation;

    let mut fb = FixtureBuilder::new();
    let str_slice_name = fb.interns.intern_str("str_slice_unchecked");

    let mut_ref_str_ty = TypeId(20);
    fb.interns.types.insert(make_desc(
        20,
        TypeKind::Reference {
            pointee: fb.ref_str_ty,
            mutable: true,
        },
        Some(4),
        None,
        Some(PointerForm::Slot),
        false,
    ));

    // 1. Local `Cell<&str>` mutated at end of loop and read at top of loop -> FatDecoupled.
    let cell_loop_fn = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 20,
            },
            instantiation: 1,
        },
        sig: Signature {
            abi: AbiSignature::default(),
            arguments: vec![fb.ref_str_ty],
            result: fb.unit_ty,
        },
        values: IndexVec::from(vec![
            val_def(fb.ref_str_ty),      // v0: input
            val_def(fb.ref_str_ty),      // v1: CellLoad(c0)
            val_def(fb.ref_slice_u8_ty), // v2: v1.as_bytes()
            val_def(fb.ref_str_ty),      // v3: &v1[1..]
        ]),
        cells: IndexVec::from(vec![CellDef {
            ty: fb.ref_str_ty,
            boxed: false,
            origin: OriginId(0),
        }]),
        blocks: IndexVec::from(vec![
            RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    op(None, OpKind::CellAlloc(CellId(0))),
                    op(
                        None,
                        OpKind::CellStore {
                            cell: CellId(0),
                            v: ValueId(0),
                        },
                    ),
                ],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: Vec::new(),
                }),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![
                    op(Some(1), OpKind::CellLoad(CellId(0))),
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(1),
                            from: fb.ref_str_ty,
                            to: fb.ref_slice_u8_ty,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 99,
                                    },
                                    instantiation: 1,
                                },
                                link_name: str_slice_name,
                            },
                            args: vec![ValueId(1)],
                            semantic: CallSemantic::Standard(StandardOperation::StrSliceUnchecked),
                            track_caller: CallerLocation::None,
                        },
                    ),
                    op(
                        None,
                        OpKind::CellStore {
                            cell: CellId(0),
                            v: ValueId(3),
                        },
                    ),
                ],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: Vec::new(),
                }),
            },
        ]),
    };
    let cell_item = fb.make_item(
        "cell_loop",
        "user",
        99,
        20,
        Linkage::exported(JsName::from("cell_loop")),
        &[],
        cell_loop_fn,
    );
    let cell_plan = run_plan(vec![cell_item]);
    assert!(
        matches!(cell_plan, StrProvenancePlan::FatDecoupled { .. }),
        "loop-carried Cell<&str> subslice must trigger FatDecoupled, got {cell_plan:?}"
    );
    assert!(!cell_plan.string_provenance_observed());

    // 2. `&mut &str` parameter mutated via `StoreThrough` and read via `Deref` -> FatDecoupled.
    let mut_ref_loop_fn = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 21,
            },
            instantiation: 1,
        },
        sig: Signature {
            abi: AbiSignature::default(),
            arguments: vec![mut_ref_str_ty],
            result: fb.unit_ty,
        },
        values: IndexVec::from(vec![
            val_def(mut_ref_str_ty),     // v0: &mut &str param
            val_def(fb.ref_str_ty),      // v1: *v0
            val_def(fb.ref_slice_u8_ty), // v2: v1.as_bytes()
            val_def(fb.ref_str_ty),      // v3: &v1[1..]
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![
            RBlock {
                params: vec![ValueId(0)],
                plain_ops: Vec::new(),
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: Vec::new(),
                }),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![
                    op(Some(1), OpKind::Deref(ValueId(0))),
                    op(
                        Some(2),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(1),
                            from: fb.ref_str_ty,
                            to: fb.ref_slice_u8_ty,
                        },
                    ),
                    op(
                        Some(3),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 99,
                                    },
                                    instantiation: 1,
                                },
                                link_name: str_slice_name,
                            },
                            args: vec![ValueId(1)],
                            semantic: CallSemantic::Standard(StandardOperation::StrSliceUnchecked),
                            track_caller: CallerLocation::None,
                        },
                    ),
                    op(
                        None,
                        OpKind::StoreThrough {
                            ptr: ValueId(0),
                            v: ValueId(3),
                        },
                    ),
                ],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: Vec::new(),
                }),
            },
        ]),
    };
    let mut_ref_item = fb.make_item(
        "mut_ref_loop",
        "user",
        99,
        21,
        Linkage::exported(JsName::from("mut_ref_loop")),
        &[],
        mut_ref_loop_fn,
    );
    let mut_ref_plan = run_plan(vec![mut_ref_item]);
    assert!(
        matches!(mut_ref_plan, StrProvenancePlan::FatDecoupled { .. }),
        "loop-carried &mut &str subslice must trigger FatDecoupled, got {mut_ref_plan:?}"
    );
    assert!(!mut_ref_plan.string_provenance_observed());
}

#[test]
fn loop_carried_mut_parser_field_str_subslice_triggers_fat_decoupled() {
    use mires_object::jir::semantic::StandardOperation;

    let mut fb = FixtureBuilder::new();
    let str_slice_name = fb.interns.intern_str("str_slice_unchecked");
    let rest_field_name = fb.interns.intern_str("rest");
    let parser_name = fb.interns.intern_str("Parser");

    let mut_ref_str_ty = TypeId(20);
    let parser_ty = TypeId(21);
    let mut_ref_parser_ty = TypeId(22);
    let ref_ref_str_ty = TypeId(23);
    fb.interns.types.insert(make_desc(
        20,
        TypeKind::Reference {
            pointee: fb.ref_str_ty,
            mutable: true,
        },
        Some(4),
        None,
        Some(PointerForm::Slot),
        false,
    ));
    fb.interns.types.insert(make_desc(
        21,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 99,
                local_hash: 21,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: parser_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(rest_field_name),
                    ty: fb.ref_str_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        Some(8),
        None,
        None,
        true,
    ));
    fb.interns.types.insert(make_desc(
        22,
        TypeKind::Reference {
            pointee: parser_ty,
            mutable: true,
        },
        Some(4),
        None,
        Some(PointerForm::Slot),
        false,
    ));
    fb.interns.types.insert(make_desc(
        23,
        TypeKind::Reference {
            pointee: fb.ref_str_ty,
            mutable: false,
        },
        Some(4),
        None,
        Some(PointerForm::Slot),
        false,
    ));

    // `&mut Parser { rest: &str }` mutated through field BorrowView + StoreThrough -> FatDecoupled.
    let parser_loop_fn = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 22,
            },
            instantiation: 1,
        },
        sig: Signature {
            abi: AbiSignature::default(),
            arguments: vec![mut_ref_parser_ty],
            result: fb.unit_ty,
        },
        values: IndexVec::from(vec![
            val_def(mut_ref_parser_ty),  // v0: &mut Parser
            val_def(ref_ref_str_ty),     // v1: &p.rest
            val_def(fb.ref_str_ty),      // v2: p.rest
            val_def(fb.ref_slice_u8_ty), // v3: p.rest.as_bytes()
            val_def(fb.ref_str_ty),      // v4: &p.rest[1..]
            val_def(mut_ref_str_ty),     // v5: &mut p.rest
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![
            RBlock {
                params: vec![ValueId(0)],
                plain_ops: Vec::new(),
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: Vec::new(),
                }),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![
                    op(
                        Some(1),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(0)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: fb.ref_str_ty,
                                },
                            ],
                            mutable: false,
                        },
                    ),
                    op(Some(2), OpKind::Deref(ValueId(1))),
                    op(
                        Some(3),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(2),
                            from: fb.ref_str_ty,
                            to: fb.ref_slice_u8_ty,
                        },
                    ),
                    op(
                        Some(4),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 99,
                                    },
                                    instantiation: 1,
                                },
                                link_name: str_slice_name,
                            },
                            args: vec![ValueId(2)],
                            semantic: CallSemantic::Standard(StandardOperation::StrSliceUnchecked),
                            track_caller: CallerLocation::None,
                        },
                    ),
                    op(
                        Some(5),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(0)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: fb.ref_str_ty,
                                },
                            ],
                            mutable: true,
                        },
                    ),
                    op(
                        None,
                        OpKind::StoreThrough {
                            ptr: ValueId(5),
                            v: ValueId(4),
                        },
                    ),
                ],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: Vec::new(),
                }),
            },
        ]),
    };
    let parser_item = fb.make_item(
        "parser_loop",
        "user",
        99,
        22,
        Linkage::exported(JsName::from("parser_loop")),
        &[],
        parser_loop_fn,
    );
    let parser_plan = run_plan(vec![parser_item]);
    assert!(
        matches!(parser_plan, StrProvenancePlan::FatDecoupled { .. }),
        "loop-carried &mut Parser.rest subslice must trigger FatDecoupled, got {parser_plan:?}"
    );
    assert!(!parser_plan.string_provenance_observed());
}

#[test]
fn unbounded_range_from_in_loop_interprocedural_as_bytes_triggers_fat_decoupled() {
    use mires_object::jir::semantic::StandardOperation;

    let mut fb = FixtureBuilder::new();
    let str_index_name = fb.interns.intern_str("str_index");
    let helper_name = fb.interns.intern_str("scan_bytes");
    let start_field = fb.interns.intern_str("start");
    let end_field = fb.interns.intern_str("end");
    let range_from_name = fb.interns.intern_str("RangeFrom");
    let range_name = fb.interns.intern_str("Range");

    let range_from_ty = TypeId(30);
    let range_ty = TypeId(31);
    fb.interns.types.insert(make_desc(
        30,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 30,
            },
            args: vec![fb.usize_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: range_from_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(start_field),
                    ty: fb.usize_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        Some(4),
        None,
        None,
        false,
    ));
    fb.interns.types.insert(make_desc(
        31,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 31,
            },
            args: vec![fb.usize_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: range_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(start_field),
                        ty: fb.usize_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(end_field),
                        ty: fb.usize_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        Some(8),
        None,
        None,
        false,
    ));

    let make_helper = || {
        make_func(
            99,
            30,
            vec![fb.ref_str_ty],
            fb.unit_ty,
            vec![fb.ref_slice_u8_ty],
            vec![op(
                Some(1),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(0),
                    from: fb.ref_str_ty,
                    to: fb.ref_slice_u8_ty,
                },
            )],
            RTerm::Return(None),
        )
    };

    let make_loop = |local_hash: u64, rng_ty: TypeId| Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash,
            },
            instantiation: 1,
        },
        sig: Signature {
            abi: AbiSignature::default(),
            arguments: vec![fb.ref_str_ty, rng_ty],
            result: fb.unit_ty,
        },
        values: IndexVec::from(vec![
            val_def(fb.ref_str_ty), // v0: input &str
            val_def(rng_ty),        // v1: RangeFrom or Range
            val_def(fb.ref_str_ty), // v2: &v0[v1]
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![
            RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: Vec::new(),
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: Vec::new(),
                }),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![
                    op(
                        Some(2),
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 99,
                                    },
                                    instantiation: 1,
                                },
                                link_name: str_index_name,
                            },
                            args: vec![ValueId(0), ValueId(1)],
                            semantic: CallSemantic::Standard(StandardOperation::StrIndex),
                            track_caller: CallerLocation::None,
                        },
                    ),
                    op(
                        None,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 99,
                                        local_hash: 30,
                                    },
                                    instantiation: 1,
                                },
                                link_name: helper_name,
                            },
                            args: vec![ValueId(2)],
                            semantic: CallSemantic::Ordinary,
                            track_caller: CallerLocation::None,
                        },
                    ),
                ],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: Vec::new(),
                }),
            },
        ]),
    };

    let helper_item = fb.make_item(
        "scan_bytes",
        "user",
        99,
        30,
        Linkage::internal(),
        &[],
        make_helper(),
    );
    let range_from_item = fb.make_item(
        "suffix_loop",
        "user",
        99,
        31,
        Linkage::exported(JsName::from("suffix_loop")),
        &["scan_bytes"],
        make_loop(31, range_from_ty),
    );
    let suffix_plan = run_plan(vec![range_from_item, helper_item.clone()]);
    assert!(
        matches!(suffix_plan, StrProvenancePlan::FatDecoupled { .. }),
        "unbounded RangeFrom &s[ix..] into callee as_bytes must trigger FatDecoupled, got {suffix_plan:?}"
    );
    assert!(!suffix_plan.string_provenance_observed());

    let bounded_item = fb.make_item(
        "bounded_loop",
        "user",
        99,
        32,
        Linkage::exported(JsName::from("bounded_loop")),
        &["scan_bytes"],
        make_loop(32, range_ty),
    );
    let bounded_plan = run_plan(vec![bounded_item, helper_item]);
    assert_eq!(
        bounded_plan,
        StrProvenancePlan::Primitive,
        "bounded Range &s[a..b] into callee as_bytes must stay Primitive"
    );
}

fn with_analysis_state<R>(
    items: Vec<(JsName, LinkItem, Func)>,
    f: impl FnOnce(&super::AnalysisState<'_>) -> R,
) -> R {
    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    for (name, item, func) in items {
        table.insert(name.clone(), item);
        funcs.insert(name, Ok(func));
    }
    let state = super::analyze_plan_with_state(
        &table,
        &funcs,
        &BTreeMap::new(),
        &[],
        StrProvenanceMode::Auto,
        false,
    );
    f(&state)
}

fn direct_call_op(
    result: Option<u32>,
    crate_id: u64,
    local_hash: u64,
    link_name: mires_object::jir::StrId,
    args: Vec<ValueId>,
    semantic: CallSemantic,
) -> Op {
    op(
        result,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id,
                        local_hash,
                    },
                    instantiation: 1,
                },
                link_name,
            },
            args,
            semantic,
            track_caller: CallerLocation::None,
        },
    )
}

fn make_str_loop_fn(
    local_hash: u64,
    arg_tys: Vec<TypeId>,
    result_ty: TypeId,
    loop_extra_tys: Vec<TypeId>,
    loop_ops: Vec<Op>,
    next_str: ValueId,
) -> Func {
    let mut values = Vec::new();
    let mut entry_params = Vec::new();
    for ty in &arg_tys {
        entry_params.push(ValueId(values.len() as u32));
        values.push(val_def(*ty));
    }
    let loop_param = ValueId(values.len() as u32);
    values.push(val_def(arg_tys[0]));
    for ty in loop_extra_tys {
        values.push(val_def(ty));
    }
    Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash,
            },
            instantiation: 1,
        },
        sig: Signature {
            abi: AbiSignature::default(),
            arguments: arg_tys,
            result: result_ty,
        },
        values: IndexVec::from(values),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![
            RBlock {
                params: entry_params,
                plain_ops: Vec::new(),
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: vec![ValueId(0)],
                }),
            },
            RBlock {
                params: vec![loop_param],
                plain_ops: loop_ops,
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: vec![next_str],
                }),
            },
        ]),
    }
}

fn transmute_op(result: u32, v: ValueId, from: TypeId, to: TypeId) -> Op {
    op(
        Some(result),
        OpKind::Cast {
            kind: CastKind::Transmute,
            v,
            from,
            to,
        },
    )
}

#[test]
fn o1_len_and_byte_index_helpers_do_not_set_uses_bytes_or_trigger_fat_str() {
    use mires_object::jir::semantic::{DropGlue, StandardOperation, UnaryOp};

    let mut fb = FixtureBuilder::new();
    let core_as_bytes_name = fb.interns.intern_str("core_as_bytes");
    let o1_cast_helper_name = fb.interns.intern_str("o1_cast_helper");
    let o1_call_helper_name = fb.interns.intern_str("o1_call_helper");
    let str_slice_name = fb.interns.intern_str("str_slice_unchecked");

    let ref_u8_ty = TypeId(40);
    fb.interns.types.insert(make_desc(
        40,
        TypeKind::Reference {
            pointee: fb.u8_ty,
            mutable: false,
        },
        Some(4),
        None,
        Some(PointerForm::Slot),
        false,
    ));

    let ptr_meta = |res: u32, v: ValueId| {
        op(
            Some(res),
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v,
                ty: fb.ref_slice_u8_ty,
            },
        )
    };
    let borrow_idx = |res: u32, v: ValueId, proj: Proj| {
        op(
            Some(res),
            OpKind::BorrowView {
                root: Root::Value(v),
                path: vec![Proj::Deref, proj],
                mutable: false,
            },
        )
    };
    let noop_drop = |v: ValueId| {
        op(
            None,
            OpKind::Drop {
                root: Root::Value(v),
                path: Vec::new(),
                glue: DropGlue::None,
            },
        )
    };

    let core_as_bytes_fn = make_func(
        1,
        10,
        vec![fb.ref_str_ty],
        fb.ref_slice_u8_ty,
        vec![fb.ref_slice_u8_ty],
        vec![transmute_op(
            1,
            ValueId(0),
            fb.ref_str_ty,
            fb.ref_slice_u8_ty,
        )],
        RTerm::Return(Some(ValueId(1))),
    );

    let o1_cast_helper_fn = make_func(
        99,
        40,
        vec![fb.ref_str_ty, fb.usize_ty],
        fb.u8_ty,
        vec![
            fb.ref_slice_u8_ty,
            fb.ref_slice_u8_ty,
            fb.usize_ty,
            ref_u8_ty,
            ref_u8_ty,
            fb.u8_ty,
            ref_u8_ty,
            fb.u8_ty,
        ],
        vec![
            transmute_op(2, ValueId(0), fb.ref_str_ty, fb.ref_slice_u8_ty),
            op(Some(3), OpKind::Copy(ValueId(2))),
            ptr_meta(4, ValueId(3)),
            borrow_idx(5, ValueId(2), Proj::Index(ValueId(1))),
            op(Some(6), OpKind::Copy(ValueId(5))),
            op(Some(7), OpKind::Deref(ValueId(6))),
            noop_drop(ValueId(6)),
            borrow_idx(
                8,
                ValueId(2),
                Proj::ConstantIndex {
                    offset: 0,
                    min_length: 1,
                    from_end: false,
                },
            ),
            op(Some(9), OpKind::Deref(ValueId(8))),
            noop_drop(ValueId(2)),
        ],
        RTerm::Return(Some(ValueId(7))),
    );

    let o1_call_helper_fn = make_func(
        99,
        41,
        vec![fb.ref_str_ty, fb.usize_ty],
        fb.u8_ty,
        vec![fb.ref_slice_u8_ty, fb.usize_ty, ref_u8_ty, fb.u8_ty],
        vec![
            direct_call_op(
                Some(2),
                1,
                10,
                core_as_bytes_name,
                vec![ValueId(0)],
                CallSemantic::Ordinary,
            ),
            ptr_meta(3, ValueId(2)),
            borrow_idx(4, ValueId(2), Proj::Index(ValueId(1))),
            op(Some(5), OpKind::Deref(ValueId(4))),
        ],
        RTerm::Return(Some(ValueId(5))),
    );

    let loop_fn = make_str_loop_fn(
        42,
        vec![fb.ref_str_ty, fb.usize_ty],
        fb.unit_ty,
        vec![
            fb.u8_ty,
            fb.u8_ty,
            fb.ref_slice_u8_ty,
            fb.usize_ty,
            fb.ref_str_ty,
        ],
        vec![
            direct_call_op(
                Some(3),
                99,
                40,
                o1_cast_helper_name,
                vec![ValueId(2), ValueId(1)],
                CallSemantic::Ordinary,
            ),
            direct_call_op(
                Some(4),
                99,
                41,
                o1_call_helper_name,
                vec![ValueId(2), ValueId(1)],
                CallSemantic::Ordinary,
            ),
            direct_call_op(
                Some(5),
                1,
                10,
                core_as_bytes_name,
                vec![ValueId(2)],
                CallSemantic::Ordinary,
            ),
            ptr_meta(6, ValueId(5)),
            direct_call_op(
                Some(7),
                1,
                99,
                str_slice_name,
                vec![ValueId(2)],
                CallSemantic::Standard(StandardOperation::StrSliceUnchecked),
            ),
        ],
        ValueId(7),
    );

    let items = vec![
        fb.make_item(
            "core_as_bytes",
            "core",
            1,
            10,
            Linkage::internal(),
            &[],
            core_as_bytes_fn,
        ),
        fb.make_item(
            "o1_cast_helper",
            "user",
            99,
            40,
            Linkage::internal(),
            &[],
            o1_cast_helper_fn,
        ),
        fb.make_item(
            "o1_call_helper",
            "user",
            99,
            41,
            Linkage::internal(),
            &["core_as_bytes"],
            o1_call_helper_fn,
        ),
        fb.make_item(
            "o1_loop",
            "user",
            99,
            42,
            Linkage::exported(JsName::from("o1_loop")),
            &["o1_cast_helper", "o1_call_helper", "core_as_bytes"],
            loop_fn,
        ),
    ];

    with_analysis_state(items, |state| {
        assert_eq!(
            state
                .summaries
                .get("core_as_bytes")
                .unwrap()
                .param_ret_str_bytes,
            1
        );
        let cast_sum = state.summaries.get("o1_cast_helper").unwrap();
        assert_eq!(cast_sum.param_uses_str_bytes, 0);
        assert_eq!(cast_sum.param_ret_str_bytes, 0);
        let call_sum = state.summaries.get("o1_call_helper").unwrap();
        assert_eq!(call_sum.param_uses_str_bytes, 0);
        assert_eq!(call_sum.param_ret_str_bytes, 0);
        assert_eq!(state.plan, StrProvenancePlan::Primitive);
    });
}

#[test]
fn slice_view_prefix_as_bytes_does_not_set_parent_param_uses_str_bytes() {
    use mires_object::jir::semantic::StandardOperation;

    let mut fb = FixtureBuilder::new();
    let consume_bytes_name = fb.interns.intern_str("consume_bytes");
    let slice_view_helper_name = fb.interns.intern_str("scan_slice_view_prefix");
    let prefix_wrapper_name = fb.interns.intern_str("prefix_wrapper");
    let scan_whole_name = fb.interns.intern_str("scan_whole");
    let scan_via_prefix_wrapper_name = fb.interns.intern_str("scan_via_prefix_wrapper");
    let str_slice_name = fb.interns.intern_str("str_slice_unchecked");

    let consume_bytes_fn = make_func(
        99,
        50,
        vec![fb.ref_slice_u8_ty],
        fb.unit_ty,
        Vec::new(),
        Vec::new(),
        RTerm::Return(None),
    );
    let raw_str_view = |res: u32, src: ValueId| {
        op(
            Some(res),
            OpKind::RawView {
                root: Root::Value(src),
                path: vec![Proj::Deref],
                mutable: false,
            },
        )
    };
    let slice_view_helper_fn = make_func(
        99,
        51,
        vec![fb.ref_str_ty, fb.usize_ty],
        fb.unit_ty,
        vec![fb.ptr_str_ty, fb.ref_str_ty, fb.ref_slice_u8_ty],
        vec![
            raw_str_view(2, ValueId(0)),
            op(
                Some(3),
                OpKind::SliceView {
                    ptr: ValueId(2),
                    len: ValueId(1),
                },
            ),
            transmute_op(4, ValueId(3), fb.ref_str_ty, fb.ref_slice_u8_ty),
            direct_call_op(
                None,
                99,
                50,
                consume_bytes_name,
                vec![ValueId(4)],
                CallSemantic::Ordinary,
            ),
        ],
        RTerm::Return(None),
    );
    let prefix_wrapper_fn = make_func(
        99,
        54,
        vec![fb.ref_str_ty, fb.usize_ty],
        fb.ref_str_ty,
        vec![fb.ptr_str_ty, fb.ref_str_ty],
        vec![
            raw_str_view(2, ValueId(0)),
            op(
                Some(3),
                OpKind::SliceView {
                    ptr: ValueId(2),
                    len: ValueId(1),
                },
            ),
        ],
        RTerm::Return(Some(ValueId(3))),
    );
    let scan_whole_fn = make_func(
        99,
        55,
        vec![fb.ref_str_ty],
        fb.unit_ty,
        vec![fb.ref_slice_u8_ty],
        vec![
            transmute_op(1, ValueId(0), fb.ref_str_ty, fb.ref_slice_u8_ty),
            direct_call_op(
                None,
                99,
                50,
                consume_bytes_name,
                vec![ValueId(1)],
                CallSemantic::Ordinary,
            ),
        ],
        RTerm::Return(None),
    );
    let scan_via_prefix_wrapper_fn = make_func(
        99,
        56,
        vec![fb.ref_str_ty, fb.usize_ty],
        fb.unit_ty,
        vec![fb.ref_str_ty],
        vec![
            direct_call_op(
                Some(2),
                99,
                54,
                prefix_wrapper_name,
                vec![ValueId(0), ValueId(1)],
                CallSemantic::Ordinary,
            ),
            direct_call_op(
                None,
                99,
                55,
                scan_whole_name,
                vec![ValueId(2)],
                CallSemantic::Ordinary,
            ),
        ],
        RTerm::Return(None),
    );
    let loop_fn = make_str_loop_fn(
        57,
        vec![fb.ref_str_ty, fb.usize_ty],
        fb.unit_ty,
        vec![fb.ref_str_ty],
        vec![
            direct_call_op(
                None,
                99,
                51,
                slice_view_helper_name,
                vec![ValueId(2), ValueId(1)],
                CallSemantic::Ordinary,
            ),
            direct_call_op(
                None,
                99,
                56,
                scan_via_prefix_wrapper_name,
                vec![ValueId(2), ValueId(1)],
                CallSemantic::Ordinary,
            ),
            direct_call_op(
                Some(3),
                1,
                99,
                str_slice_name,
                vec![ValueId(2)],
                CallSemantic::Standard(StandardOperation::StrSliceUnchecked),
            ),
        ],
        ValueId(3),
    );

    let items = vec![
        fb.make_item(
            "consume_bytes",
            "user",
            99,
            50,
            Linkage::internal(),
            &[],
            consume_bytes_fn,
        ),
        fb.make_item(
            "scan_slice_view_prefix",
            "user",
            99,
            51,
            Linkage::internal(),
            &["consume_bytes"],
            slice_view_helper_fn,
        ),
        fb.make_item(
            "prefix_wrapper",
            "user",
            99,
            54,
            Linkage::internal(),
            &[],
            prefix_wrapper_fn,
        ),
        fb.make_item(
            "scan_whole",
            "user",
            99,
            55,
            Linkage::internal(),
            &["consume_bytes"],
            scan_whole_fn,
        ),
        fb.make_item(
            "scan_via_prefix_wrapper",
            "user",
            99,
            56,
            Linkage::internal(),
            &["prefix_wrapper", "scan_whole"],
            scan_via_prefix_wrapper_fn,
        ),
        fb.make_item(
            "prefix_loop",
            "user",
            99,
            57,
            Linkage::exported(JsName::from("prefix_loop")),
            &["scan_slice_view_prefix", "scan_via_prefix_wrapper"],
            loop_fn,
        ),
    ];

    with_analysis_state(items, |state| {
        assert_eq!(
            state
                .summaries
                .get("scan_slice_view_prefix")
                .unwrap()
                .param_uses_str_bytes,
            0
        );
        let pw = state.summaries.get("prefix_wrapper").unwrap();
        assert_eq!(pw.param_ret_passthrough, 1);
        assert_eq!(pw.param_ret_whole_str, 0);
        assert_eq!(
            state
                .summaries
                .get("scan_via_prefix_wrapper")
                .unwrap()
                .param_uses_str_bytes,
            0
        );
        assert_eq!(state.plan, StrProvenancePlan::Primitive);
    });
}

#[test]
fn str_get_range_to_prefix_as_bytes_does_not_set_parent_param_uses_str_bytes() {
    use mires_object::jir::semantic::StandardOperation;

    let mut fb = FixtureBuilder::new();
    let consume_bytes_name = fb.interns.intern_str("consume_bytes");
    let str_get_name = fb.interns.intern_str("core_str_get");
    let end_field = fb.interns.intern_str("end");
    let range_to_name = fb.interns.intern_str("RangeTo");

    let range_to_ty = TypeId(45);
    fb.interns.types.insert(make_desc(
        45,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 45,
            },
            args: vec![fb.usize_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: range_to_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(end_field),
                    ty: fb.usize_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        Some(4),
        None,
        None,
        false,
    ));

    let consume_bytes_fn = make_func(
        99,
        50,
        vec![fb.ref_slice_u8_ty],
        fb.unit_ty,
        Vec::new(),
        Vec::new(),
        RTerm::Return(None),
    );
    let core_str_get_fn = make_func(
        1,
        52,
        vec![fb.ref_str_ty, range_to_ty],
        fb.ref_str_ty,
        Vec::new(),
        Vec::new(),
        RTerm::Return(Some(ValueId(0))),
    );
    let str_get_helper_fn = make_func(
        99,
        53,
        vec![fb.ref_str_ty, range_to_ty],
        fb.unit_ty,
        vec![fb.ref_str_ty, fb.ref_slice_u8_ty],
        vec![
            direct_call_op(
                Some(2),
                1,
                52,
                str_get_name,
                vec![ValueId(0), ValueId(1)],
                CallSemantic::Standard(StandardOperation::StrGet),
            ),
            transmute_op(3, ValueId(2), fb.ref_str_ty, fb.ref_slice_u8_ty),
            direct_call_op(
                None,
                99,
                50,
                consume_bytes_name,
                vec![ValueId(3)],
                CallSemantic::Ordinary,
            ),
        ],
        RTerm::Return(None),
    );

    let items = vec![
        fb.make_item(
            "consume_bytes",
            "user",
            99,
            50,
            Linkage::internal(),
            &[],
            consume_bytes_fn,
        ),
        fb.make_item(
            "core_str_get",
            "core",
            1,
            52,
            Linkage::internal(),
            &[],
            core_str_get_fn,
        ),
        fb.make_item(
            "scan_str_get_range_to",
            "user",
            99,
            53,
            Linkage::exported(JsName::from("scan_str_get_range_to")),
            &["core_str_get", "consume_bytes"],
            str_get_helper_fn,
        ),
    ];

    with_analysis_state(items, |state| {
        assert_eq!(
            state
                .summaries
                .get("scan_str_get_range_to")
                .unwrap()
                .param_uses_str_bytes,
            0
        );
    });
}

#[test]
fn whole_param_as_bytes_direct_and_via_wrapper_triggers_fat_decoupled() {
    use mires_object::jir::semantic::StandardOperation;

    let mut fb = FixtureBuilder::new();
    let consume_bytes_name = fb.interns.intern_str("consume_bytes");
    let id_wrapper_name = fb.interns.intern_str("id_wrapper");
    let scan_direct_name = fb.interns.intern_str("scan_direct");
    let scan_wrapped_name = fb.interns.intern_str("scan_wrapped");
    let str_slice_name = fb.interns.intern_str("str_slice_unchecked");

    let consume_bytes_fn = make_func(
        99,
        60,
        vec![fb.ref_slice_u8_ty],
        fb.unit_ty,
        Vec::new(),
        Vec::new(),
        RTerm::Return(None),
    );
    let id_wrapper_fn = make_func(
        99,
        61,
        vec![fb.ref_str_ty],
        fb.ref_str_ty,
        vec![fb.ref_str_ty],
        vec![op(
            Some(1),
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: ValueId(0),
                from: fb.ref_str_ty,
                to: fb.ref_str_ty,
            },
        )],
        RTerm::Return(Some(ValueId(1))),
    );
    let scan_direct_fn = make_func(
        99,
        62,
        vec![fb.ref_str_ty],
        fb.unit_ty,
        vec![fb.ref_slice_u8_ty],
        vec![
            op(
                Some(1),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(0),
                    from: fb.ref_str_ty,
                    to: fb.ref_slice_u8_ty,
                },
            ),
            direct_call_op(
                None,
                99,
                60,
                consume_bytes_name,
                vec![ValueId(1)],
                CallSemantic::Ordinary,
            ),
        ],
        RTerm::Return(None),
    );
    let scan_wrapped_fn = make_func(
        99,
        63,
        vec![fb.ref_str_ty],
        fb.unit_ty,
        vec![fb.ref_str_ty],
        vec![
            direct_call_op(
                Some(1),
                99,
                61,
                id_wrapper_name,
                vec![ValueId(0)],
                CallSemantic::Ordinary,
            ),
            direct_call_op(
                None,
                99,
                62,
                scan_direct_name,
                vec![ValueId(1)],
                CallSemantic::Ordinary,
            ),
        ],
        RTerm::Return(None),
    );
    let make_loop = |local_hash: u64, callee_hash: u64, callee_name| {
        make_str_loop_fn(
            local_hash,
            vec![fb.ref_str_ty],
            fb.unit_ty,
            vec![fb.ref_str_ty],
            vec![
                direct_call_op(
                    None,
                    99,
                    callee_hash,
                    callee_name,
                    vec![ValueId(1)],
                    CallSemantic::Ordinary,
                ),
                direct_call_op(
                    Some(2),
                    1,
                    99,
                    str_slice_name,
                    vec![ValueId(1)],
                    CallSemantic::Standard(StandardOperation::StrSliceUnchecked),
                ),
            ],
            ValueId(2),
        )
    };

    let direct_items = vec![
        fb.make_item(
            "consume_bytes",
            "user",
            99,
            60,
            Linkage::internal(),
            &[],
            consume_bytes_fn.clone(),
        ),
        fb.make_item(
            "scan_direct",
            "user",
            99,
            62,
            Linkage::internal(),
            &["consume_bytes"],
            scan_direct_fn.clone(),
        ),
        fb.make_item(
            "direct_loop",
            "user",
            99,
            64,
            Linkage::exported(JsName::from("direct_loop")),
            &["scan_direct"],
            make_loop(64, 62, scan_direct_name),
        ),
    ];
    with_analysis_state(direct_items, |state| {
        assert_eq!(
            state
                .summaries
                .get("scan_direct")
                .unwrap()
                .param_uses_str_bytes,
            1
        );
        assert!(matches!(state.plan, StrProvenancePlan::FatDecoupled { .. }));
        assert!(!state.plan.string_provenance_observed());
    });

    let wrapped_items = vec![
        fb.make_item(
            "consume_bytes",
            "user",
            99,
            60,
            Linkage::internal(),
            &[],
            consume_bytes_fn,
        ),
        fb.make_item(
            "id_wrapper",
            "user",
            99,
            61,
            Linkage::internal(),
            &[],
            id_wrapper_fn,
        ),
        fb.make_item(
            "scan_direct",
            "user",
            99,
            62,
            Linkage::internal(),
            &["consume_bytes"],
            scan_direct_fn,
        ),
        fb.make_item(
            "scan_wrapped",
            "user",
            99,
            63,
            Linkage::internal(),
            &["id_wrapper", "scan_direct"],
            scan_wrapped_fn,
        ),
        fb.make_item(
            "wrapped_loop",
            "user",
            99,
            65,
            Linkage::exported(JsName::from("wrapped_loop")),
            &["scan_wrapped"],
            make_loop(65, 63, scan_wrapped_name),
        ),
    ];
    with_analysis_state(wrapped_items, |state| {
        assert_eq!(
            state
                .summaries
                .get("id_wrapper")
                .unwrap()
                .param_ret_whole_str,
            1
        );
        assert_eq!(
            state
                .summaries
                .get("scan_wrapped")
                .unwrap()
                .param_uses_str_bytes,
            1
        );
        assert!(matches!(state.plan, StrProvenancePlan::FatDecoupled { .. }));
        assert!(!state.plan.string_provenance_observed());
    });
}

#[test]
fn byte_loop_slice_view_preserves_loop_carried_only_when_offset() {
    use mires_object::jir::semantic::StandardOperation;

    let mut fb = FixtureBuilder::new();
    let consume_bytes_name = fb.interns.intern_str("consume_bytes");
    let str_slice_name = fb.interns.intern_str("str_slice_unchecked");

    let consume_bytes_fn = make_func(
        99,
        70,
        vec![fb.ref_slice_u8_ty],
        fb.unit_ty,
        Vec::new(),
        Vec::new(),
        RTerm::Return(None),
    );
    let prefix_loop_fn = make_str_loop_fn(
        71,
        vec![fb.ref_str_ty, fb.usize_ty],
        fb.unit_ty,
        vec![
            fb.ptr_str_ty,
            fb.ref_str_ty,
            fb.ref_slice_u8_ty,
            fb.ref_str_ty,
        ],
        vec![
            op(
                Some(3),
                OpKind::RawView {
                    root: Root::Value(ValueId(2)),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
            ),
            op(
                Some(4),
                OpKind::SliceView {
                    ptr: ValueId(3),
                    len: ValueId(1),
                },
            ),
            op(
                Some(5),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(4),
                    from: fb.ref_str_ty,
                    to: fb.ref_slice_u8_ty,
                },
            ),
            direct_call_op(
                None,
                99,
                70,
                consume_bytes_name,
                vec![ValueId(5)],
                CallSemantic::Ordinary,
            ),
            direct_call_op(
                Some(6),
                1,
                99,
                str_slice_name,
                vec![ValueId(2)],
                CallSemantic::Standard(StandardOperation::StrSliceUnchecked),
            ),
        ],
        ValueId(6),
    );
    let offset_loop_fn = make_str_loop_fn(
        72,
        vec![fb.ref_str_ty, fb.usize_ty],
        fb.unit_ty,
        vec![
            fb.ptr_str_ty,
            fb.ptr_str_ty,
            fb.ref_str_ty,
            fb.ref_slice_u8_ty,
            fb.ref_str_ty,
        ],
        vec![
            op(
                Some(3),
                OpKind::RawView {
                    root: Root::Value(ValueId(2)),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
            ),
            op(
                Some(4),
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: ValueId(3),
                    r: ValueId(1),
                    ty: fb.ptr_str_ty,
                },
            ),
            op(
                Some(5),
                OpKind::SliceView {
                    ptr: ValueId(4),
                    len: ValueId(1),
                },
            ),
            op(
                Some(6),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(5),
                    from: fb.ref_str_ty,
                    to: fb.ref_slice_u8_ty,
                },
            ),
            direct_call_op(
                None,
                99,
                70,
                consume_bytes_name,
                vec![ValueId(6)],
                CallSemantic::Ordinary,
            ),
            direct_call_op(
                Some(7),
                1,
                99,
                str_slice_name,
                vec![ValueId(2)],
                CallSemantic::Standard(StandardOperation::StrSliceUnchecked),
            ),
        ],
        ValueId(7),
    );

    let consume_item = fb.make_item(
        "consume_bytes",
        "user",
        99,
        70,
        Linkage::internal(),
        &[],
        consume_bytes_fn,
    );
    let prefix_item = fb.make_item(
        "prefix_slice_view_loop",
        "user",
        99,
        71,
        Linkage::exported(JsName::from("prefix_slice_view_loop")),
        &["consume_bytes"],
        prefix_loop_fn,
    );
    assert_eq!(
        run_plan(vec![prefix_item, consume_item.clone()]),
        StrProvenancePlan::Primitive
    );

    let offset_item = fb.make_item(
        "offset_slice_view_loop",
        "user",
        99,
        72,
        Linkage::exported(JsName::from("offset_slice_view_loop")),
        &["consume_bytes"],
        offset_loop_fn,
    );
    let offset_plan = run_plan(vec![offset_item, consume_item]);
    assert!(matches!(
        offset_plan,
        StrProvenancePlan::FatDecoupled { .. }
    ));
    assert!(!offset_plan.string_provenance_observed());
}

#[test]
fn mutually_recursive_ast_types_do_not_blow_up_leaf_or_subslice_walks() {
    use super::demand::{count_type_str_leaves_cached, ty_carries_str_subslice, StrLeafCount};
    use mires_object::jir::types::{
        AdtKind, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts,
        TypeDescriptor, VariantDescriptor,
    };

    let mut interns = Interns::new();
    let v_name = interns.intern_str("V");
    let f_name = interns.intern_str("_0");
    let str_ty = TypeId(1);
    let ref_str_ty = TypeId(2);
    let u32_ty = TypeId(3);

    let mk_js = |id: TypeId, is_indirect: bool| JsFacts {
        is_indirect,
        needs_clone: is_indirect,
        ..JsFacts::plain(id)
    };

    interns.types.insert(TypeDescriptor {
        id: str_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unknown(false),
        js: mk_js(str_ty, false),
    });
    interns.types.insert(TypeDescriptor {
        id: ref_str_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(ref_str_ty, false),
    });
    interns.types.insert(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(u32_ty, false),
    });

    // Build a 24-node complete mutually-recursive enum clique with NO `&str` leaves
    // (24! simple paths — exponential without memoization, linear with worklist fixpoint).
    let base_zero = 100u128;
    let n = 24u128;
    for i in 0..n {
        let mut variants = Vec::new();
        for j in 0..n {
            if i == j {
                continue;
            }
            variants.push(VariantDescriptor {
                name: v_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_name),
                    ty: TypeId(base_zero + j),
                    offset: 0,
                }]),
                logical_discr: j as i128,
            });
        }
        variants.push(VariantDescriptor {
            name: v_name,
            fields: IndexVec::from(vec![FieldDescriptor {
                key: FieldKey::Name(f_name),
                ty: u32_ty,
                offset: 0,
            }]),
            logical_discr: n as i128,
        });
        interns.types.insert(TypeDescriptor {
            id: TypeId(base_zero + i),
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 99,
                    local_hash: (base_zero + i) as u64,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(variants),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::unknown(true),
            js: mk_js(TypeId(base_zero + i), true),
        });
    }

    // Recursive `enum List<'a> { Nil, Cons(&'a str, &'a List<'a>) }` holds arbitrarily many `&str`s.
    let list_ty = TypeId(200);
    let ref_list_ty = TypeId(201);
    interns.types.insert(TypeDescriptor {
        id: ref_list_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: list_ty,
            mutable: false,
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(ref_list_ty, false),
    });
    interns.types.insert(TypeDescriptor {
        id: list_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 99,
                local_hash: 200,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: v_name,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: v_name,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(f_name),
                                ty: ref_str_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(f_name),
                                ty: ref_list_ty,
                                offset: 8,
                            },
                        ]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(list_ty, true),
    });

    // Acyclic `enum OptStr<'a> { None, Some(&'a str) }` holds at most one `&str`.
    let opt_str_ty = TypeId(202);
    interns.types.insert(TypeDescriptor {
        id: opt_str_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 99,
                local_hash: 202,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: v_name,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: v_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f_name),
                            ty: ref_str_ty,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::unknown(true),
        js: mk_js(opt_str_ty, true),
    });

    let mut leaf_cache = BTreeMap::new();
    assert_eq!(
        count_type_str_leaves_cached(&interns.types, TypeId(base_zero), &mut leaf_cache),
        StrLeafCount::Zero
    );
    assert_eq!(
        count_type_str_leaves_cached(&interns.types, list_ty, &mut leaf_cache),
        StrLeafCount::Many
    );
    assert_eq!(
        count_type_str_leaves_cached(&interns.types, opt_str_ty, &mut leaf_cache),
        StrLeafCount::One
    );

    let mut subslice_cache = BTreeMap::new();
    assert!(!ty_carries_str_subslice(
        &interns.types,
        TypeId(base_zero),
        &mut subslice_cache
    ));
    assert!(ty_carries_str_subslice(
        &interns.types,
        list_ty,
        &mut subslice_cache
    ));
}
