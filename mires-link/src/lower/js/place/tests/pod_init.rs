use std::collections::BTreeSet;
use std::num::NonZeroU64;

use mires_jir_ssa::repr::{Func, OpKind, Proj, RBlock, RCallee, RTerm, Root, ValueId};
use mires_object::index_vec::IndexVec;
use mires_object::item::JsName;
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::CallerLocation;
use mires_object::jir::semantic::{
    AbiSignature, CallSemantic, CastKind, DefinitionId, ItemId, Signature, StandardOperation,
};
use mires_object::jir::types::{
    FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
    TransparentField, TypeDescriptor, TypeId, TypeKind,
};
use mires_object::opts::{Opts, Profile};

use super::{lower_release_func, mk_op, plain_js, vdef};
use crate::analysis::heap::{AddrFreeRefParams, HeapPlan};
use crate::lower::js::ptr::is_deeply_freeze_and_uninit_free;

const T_U32: TypeId = TypeId(1);
const T_USIZE: TypeId = TypeId(2);
const T_PAIR: TypeId = TypeId(3);
const T_PTR_PAIR: TypeId = TypeId(4);
const T_REF_PAIR: TypeId = TypeId(5);
const T_REF_MUT_PAIR: TypeId = TypeId(6);
const T_UC_U32: TypeId = TypeId(7);
const T_UC_PAIR: TypeId = TypeId(8);
const T_PTR_UC_PAIR: TypeId = TypeId(9);
const T_REF_UC_PAIR: TypeId = TypeId(10);
const T_MU_U32: TypeId = TypeId(11);
const T_MU_PAIR: TypeId = TypeId(12);
const T_PTR_MU_PAIR: TypeId = TypeId(13);
const T_REF_MU_PAIR: TypeId = TypeId(14);
const T_MU_WHOLE_PAIR: TypeId = TypeId(15);
const T_PTR_MU_WHOLE: TypeId = TypeId(16);
const T_VEC_PAIR: TypeId = TypeId(17);
const T_REF_MUT_VEC: TypeId = TypeId(18);
const T_SLICE_PAIR: TypeId = TypeId(19);
const T_REF_MUT_SLICE: TypeId = TypeId(20);

struct PodInitFixture {
    interns: Interns,
    s_as_mut_slice: StrId,
    s_consume: StrId,
    opts: Opts,
    heap: HeapPlan,
}

fn pod_init_fixture() -> PodInitFixture {
    let mut interns = Interns::new();
    intern_pod_init_adts(&mut interns);
    intern_pod_init_ptrs(&mut interns);
    let s_as_mut_slice = interns.intern_str("vec_as_mut_slice");
    let s_consume = interns.intern_str("consume_addr_free");

    let opts = Opts::for_profile(Profile::ReleaseSpeed);
    let mut addr_free = AddrFreeRefParams::empty();
    addr_free
        .no_addr_no_ret
        .insert(JsName::from("consume_addr_free"), 1);
    let heap = HeapPlan::default()
        .with_packed_arr_vec_types(BTreeSet::from([T_VEC_PAIR]))
        .with_addr_free_ref_params(addr_free);

    PodInitFixture {
        interns,
        s_as_mut_slice,
        s_consume,
        opts,
        heap,
    }
}

fn intern_pod_init_adts(interns: &mut Interns) {
    let s_uc = interns.intern_str("UnsafeCell");
    let s_mu = interns.intern_str("MaybeUninit");
    let s_uc_pair = interns.intern_str("AtomicPair");
    let s_mu_pair = interns.intern_str("UninitPair");
    let s_a = interns.intern_str("a");
    let s_b = interns.intern_str("b");
    let s_vec = interns.intern_str("Vec");

    let sized = |sz: u64, al: u64| LayoutFacts::sized(sz, NonZeroU64::new(al).unwrap());
    for (id, w) in [(T_U32, IntWidth::W32), (T_USIZE, IntWidth::W32)] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: w,
            },
            layout: sized(4, 4),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Int(IntFacts {
                    signed: false,
                    width: w,
                }),
                ..plain_js(id, false)
            },
        });
    }

    let pair_fields = vec![
        FieldDescriptor {
            key: FieldKey::Index(0),
            ty: T_U32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Index(1),
            ty: T_U32,
            offset: 4,
        },
    ];
    interns.intern_type(TypeDescriptor {
        id: T_PAIR,
        name: None,
        kind: TypeKind::Tuple(vec![T_U32, T_U32]),
        layout: sized(8, 4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::PositionalFields(
                mires_object::index_vec::IndexVec::from(pair_fields),
            ),
            ..plain_js(T_PAIR, true)
        },
    });

    interns.intern_type(TypeDescriptor {
        id: T_UC_U32,
        name: Some(s_uc),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 10,
            },
            args: vec![T_U32],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_uc,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: T_U32,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: sized(4, 4),
        js: JsFacts {
            transparent: Some(TransparentField {
                field: mires_object::jir::types::FieldIdx(0),
                ty: T_U32,
            }),
            ..plain_js(T_U32, false)
        },
    });

    let uc_pair_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(s_a),
            ty: T_UC_U32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_b),
            ty: T_U32,
            offset: 4,
        },
    ];
    interns.intern_type(TypeDescriptor {
        id: T_UC_PAIR,
        name: Some(s_uc_pair),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 11,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_uc_pair,
                fields: mires_object::index_vec::IndexVec::from(uc_pair_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: sized(8, 4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::Plain,
            ..plain_js(T_UC_PAIR, true)
        },
    });

    interns.intern_type(TypeDescriptor {
        id: T_MU_U32,
        name: Some(s_mu),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 12,
            },
            args: vec![T_U32],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Union {
                name: s_mu,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: T_U32,
                    offset: 0,
                }]),
                opaque: false,
            },
        },
        layout: sized(4, 4),
        js: JsFacts {
            crosses_transparent_union: true,
            transparent: Some(TransparentField {
                field: mires_object::jir::types::FieldIdx(0),
                ty: T_U32,
            }),
            ..plain_js(T_U32, false)
        },
    });

    let mu_pair_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(s_a),
            ty: T_MU_U32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_b),
            ty: T_MU_U32,
            offset: 4,
        },
    ];
    interns.intern_type(TypeDescriptor {
        id: T_MU_PAIR,
        name: Some(s_mu_pair),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 13,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_mu_pair,
                fields: mires_object::index_vec::IndexVec::from(mu_pair_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: sized(8, 4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::Plain,
            ..plain_js(T_MU_PAIR, true)
        },
    });

    interns.intern_type(TypeDescriptor {
        id: T_MU_WHOLE_PAIR,
        name: Some(s_mu),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 14,
            },
            args: vec![T_PAIR],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Union {
                name: s_mu,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: T_PAIR,
                    offset: 0,
                }]),
                opaque: false,
            },
        },
        layout: sized(8, 4),
        js: JsFacts {
            crosses_transparent_union: true,
            transparent: Some(TransparentField {
                field: mires_object::jir::types::FieldIdx(0),
                ty: T_PAIR,
            }),
            ..plain_js(T_PAIR, true)
        },
    });

    interns.intern_type(TypeDescriptor {
        id: T_VEC_PAIR,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 20,
            },
            args: vec![T_PAIR],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_vec,
                fields: mires_object::index_vec::IndexVec::new(),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: sized(12, 4),
        js: plain_js(T_VEC_PAIR, true),
    });

    interns.intern_type(TypeDescriptor {
        id: T_SLICE_PAIR,
        name: None,
        kind: TypeKind::Slice(T_PAIR),
        layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
        js: plain_js(T_SLICE_PAIR, true),
    });
}

fn intern_pod_init_ptrs(interns: &mut Interns) {
    let sized = |sz: u64, al: u64| LayoutFacts::sized(sz, NonZeroU64::new(al).unwrap());
    for (id, kind, sz, pf) in [
        (
            T_PTR_PAIR,
            TypeKind::RawPointer {
                pointee: T_PAIR,
                mutable: true,
            },
            4,
            PointerForm::Slot,
        ),
        (
            T_REF_PAIR,
            TypeKind::Reference {
                pointee: T_PAIR,
                mutable: false,
            },
            4,
            PointerForm::Thin,
        ),
        (
            T_REF_MUT_PAIR,
            TypeKind::Reference {
                pointee: T_PAIR,
                mutable: true,
            },
            4,
            PointerForm::Thin,
        ),
        (
            T_PTR_UC_PAIR,
            TypeKind::RawPointer {
                pointee: T_UC_PAIR,
                mutable: true,
            },
            4,
            PointerForm::Slot,
        ),
        (
            T_REF_UC_PAIR,
            TypeKind::Reference {
                pointee: T_UC_PAIR,
                mutable: false,
            },
            4,
            PointerForm::Thin,
        ),
        (
            T_PTR_MU_PAIR,
            TypeKind::RawPointer {
                pointee: T_MU_PAIR,
                mutable: true,
            },
            4,
            PointerForm::Slot,
        ),
        (
            T_REF_MU_PAIR,
            TypeKind::Reference {
                pointee: T_MU_PAIR,
                mutable: false,
            },
            4,
            PointerForm::Thin,
        ),
        (
            T_PTR_MU_WHOLE,
            TypeKind::RawPointer {
                pointee: T_MU_WHOLE_PAIR,
                mutable: false,
            },
            4,
            PointerForm::Slot,
        ),
        (
            T_REF_MUT_VEC,
            TypeKind::Reference {
                pointee: T_VEC_PAIR,
                mutable: true,
            },
            4,
            PointerForm::Thin,
        ),
        (
            T_REF_MUT_SLICE,
            TypeKind::Reference {
                pointee: T_SLICE_PAIR,
                mutable: true,
            },
            8,
            PointerForm::FatSlice,
        ),
    ] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind,
            layout: sized(sz, 4),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Pointer(pf),
                ..plain_js(id, false)
            },
        });
    }
}

struct DerefBorrowCase {
    name: &'static str,
    ptr_ty: TypeId,
    ref_ty: TypeId,
    mutable: bool,
    observe_addr: bool,
}

fn lower_deref_borrow(fix: &PodInitFixture, case: DerefBorrowCase) -> String {
    let mut values = vec![vdef(case.ptr_ty), vdef(case.ref_ty)];
    let mut ops = vec![mk_op(
        Some(1),
        OpKind::BorrowView {
            root: Root::Value(ValueId(0)),
            path: vec![Proj::Deref],
            mutable: case.mutable,
        },
    )];
    let (ret_ty, ret_v) = if case.observe_addr {
        values.push(vdef(T_USIZE));
        ops.push(mk_op(
            Some(2),
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: ValueId(1),
                from: case.ref_ty,
                to: T_USIZE,
            },
        ));
        (T_USIZE, ValueId(2))
    } else {
        // Pass `&T` / `&mut T` to an address-free callee so `borrow_view_for` runs with
        // `track_addr == false` (hitting `read_indirect_borrow_place` without being fused
        // away into a field `Read`).
        values.push(vdef(T_U32));
        ops.push(mk_op(
            Some(2),
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 8,
                            local_hash: 90,
                        },
                        instantiation: 0,
                    },
                    link_name: fix.s_consume,
                },
                args: vec![ValueId(1)],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
        ));
        (T_U32, ValueId(2))
    };
    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 8,
                local_hash: 1,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![case.ptr_ty],
            result: ret_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(values),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: ops,
            term: RTerm::Return(Some(ret_v)),
        }]),
    };
    lower_release_func(case.name, &func, &fix.interns, &fix.opts, &fix.heap)
}

fn assert_packed_mut_and_mu_cast_in_node(fix: &PodInitFixture) {
    // Positive 3: mutable borrow of an element from a `packed_arr_vec_types` `Vec<(u32, u32)>`
    // (`NativeVecAsMutSlice`) elides `pod_init_ref` completely!
    let func_packed_mut = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 8,
                local_hash: 2,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![T_REF_MUT_VEC, T_USIZE],
            result: T_U32,
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(T_REF_MUT_VEC),   // 0: &mut Vec<(u32, u32)>
            vdef(T_USIZE),         // 1: idx
            vdef(T_REF_MUT_SLICE), // 2: NativeVecAsMutSlice(v0)
            vdef(T_REF_MUT_PAIR),  // 3: &mut (*v2)[v1]
            vdef(T_U32),           // 4: consume_addr_free(v3)
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(
                    Some(2),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 99,
                                },
                                instantiation: 0,
                            },
                            link_name: fix.s_as_mut_slice,
                        },
                        args: vec![ValueId(0)],
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
                        track_caller: CallerLocation::None,
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(2)),
                        path: vec![Proj::Deref, Proj::Index(ValueId(1))],
                        mutable: true,
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 8,
                                    local_hash: 90,
                                },
                                instantiation: 0,
                            },
                            link_name: fix.s_consume,
                        },
                        args: vec![ValueId(3)],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };
    let js_pm = lower_release_func(
        "packed_mut_elem",
        &func_packed_mut,
        &fix.interns,
        &fix.opts,
        &fix.heap,
    );
    assert!(
        !js_pm.contains("pod_init_ref") && !js_pm.contains("pod_init_slot"),
        "mutable borrow from packed_arr_vec_types NativeVecAsMutSlice must elide pod_init_ref/slot:\n{js_pm}"
    );

    // Positive 4 & Soundness (in Node): `*const MaybeUninit<(u32, u32)> -> *const (u32, u32)`
    // cast in `cast.rs` emits inline fast-path guard skipping `pod_init_slot` on initialized
    // numeric slots & null `0`, while initializing `undefined` slots & string keys on polluted
    // prototypes!
    let func_mu_cast = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 8,
                local_hash: 3,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![T_PTR_MU_WHOLE],
            result: T_PTR_PAIR,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(T_PTR_MU_WHOLE), vdef(T_PTR_PAIR)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![mk_op(
                Some(1),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: T_PTR_MU_WHOLE,
                    to: T_PTR_PAIR,
                },
            )],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };
    let js_mc = lower_release_func(
        "mu_to_pair_ptr",
        &func_mu_cast,
        &fix.interns,
        &fix.opts,
        &fix.heap,
    );
    assert!(
        js_mc.contains("pod_init_slot") && js_mc.contains("undefined"),
        "MaybeUninit->T cast in ReleaseSpeed must inline-guard pod_init_slot:\n{js_mc}"
    );

    let script = format!(
        "{shim}\n\
         let initCalls = 0;\n\
         const origInit = __rt.pod_init_slot;\n\
         __rt.pod_init_slot = (...a) => {{ initCalls++; return origInit(...a); }};\n\
         {js_mc}\n\
         // 1. Initialized numeric slot skips pod_init_slot.\n\
         const initSlot = {{ $b: [{{ _0: 7, _1: 9 }}], $o: 0 }};\n\
         initCalls = 0;\n\
         const r1 = mu_to_pair_ptr(initSlot);\n\
         if (r1 !== initSlot || initCalls !== 0) throw new Error('initialized slot called pod_init_slot: ' + initCalls);\n\
         // 2. Null/dangling numeric pointer skips pod_init_slot.\n\
         if (mu_to_pair_ptr(0) !== 0 || initCalls !== 0) throw new Error('null ptr called pod_init_slot: ' + initCalls);\n\
         // 3. Uninitialized numeric slot calls pod_init_slot and materializes [0, 0].\n\
         const uninitSlot = {{ $b: [undefined], $o: 0 }};\n\
         const r3 = mu_to_pair_ptr(uninitSlot);\n\
         if (r3 !== uninitSlot || initCalls !== 1 || uninitSlot.$b[0][0] !== 0 || uninitSlot.$b[0][1] !== 0) throw new Error('uninit slot not materialized');\n\
         // 4. Polluted prototype string-keyed slot STILL calls pod_init_slot and sets own property!\n\
         Object.prototype.leakField = [99, 99];\n\
         try {{\n\
           const obj = {{}};\n\
           const strSlot = {{ $b: obj, $o: 'leakField' }};\n\
           initCalls = 0;\n\
           mu_to_pair_ptr(strSlot);\n\
           if (initCalls !== 1 || !Object.prototype.hasOwnProperty.call(obj, 'leakField') || obj.leakField[0] !== 0) {{\n\
             throw new Error('polluted-proto string slot was not initialized');\n\
           }}\n\
         }} finally {{\n\
           delete Object.prototype.leakField;\n\
         }}\n\
         console.log('OK');\n",
        shim = mires_runtime::runtime_shim::SHIM,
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
fn pod_init_elision_and_fail_closed_on_freeze_uninit_and_unsafe_cell() {
    let fix = pod_init_fixture();

    // Direct predicate checks for `is_deeply_freeze_and_uninit_free`.
    assert!(is_deeply_freeze_and_uninit_free(
        &fix.interns.types,
        &fix.interns,
        T_PAIR
    ));
    assert!(!is_deeply_freeze_and_uninit_free(
        &fix.interns.types,
        &fix.interns,
        T_UC_PAIR
    ));
    assert!(!is_deeply_freeze_and_uninit_free(
        &fix.interns.types,
        &fix.interns,
        T_MU_PAIR
    ));
    assert!(!is_deeply_freeze_and_uninit_free(
        &fix.interns.types,
        &fix.interns,
        T_MU_WHOLE_PAIR
    ));

    // Positive 1: `&*raw_ptr` (`mutable: false`, `!track_addr`) on deeply-Freeze, uninit-free
    // `(u32, u32)` elides `PodInitRef` and `!== undefined` guard completely!
    let js_shared_pair = lower_deref_borrow(
        &fix,
        DerefBorrowCase {
            name: "read_pair",
            ptr_ty: T_PTR_PAIR,
            ref_ty: T_REF_PAIR,
            mutable: false,
            observe_addr: false,
        },
    );
    assert!(
        !js_shared_pair.contains("pod_init_ref") && !js_shared_pair.contains("undefined"),
        "shared non-addr-tracked borrow of (u32, u32) must elide pod_init_ref and undefined check:\n{js_shared_pair}"
    );

    // Negative 1 (`bitvec` soundness): `&*raw_ptr` on `AtomicPair` (`UnsafeCell<u32>`) MUST keep `pod_init_ref`!
    let js_uc_pair = lower_deref_borrow(
        &fix,
        DerefBorrowCase {
            name: "read_uc_pair",
            ptr_ty: T_PTR_UC_PAIR,
            ref_ty: T_REF_UC_PAIR,
            mutable: false,
            observe_addr: false,
        },
    );
    assert!(
        js_uc_pair.contains("pod_init_ref"),
        "shared borrow of UnsafeCell-containing struct MUST keep pod_init_ref:\n{js_uc_pair}"
    );

    // Negative 2 (`MaybeUninit` field soundness): `&*raw_ptr` on `UninitPair` MUST keep `pod_init_ref`!
    let js_mu_pair = lower_deref_borrow(
        &fix,
        DerefBorrowCase {
            name: "read_mu_pair",
            ptr_ty: T_PTR_MU_PAIR,
            ref_ty: T_REF_MU_PAIR,
            mutable: false,
            observe_addr: false,
        },
    );
    assert!(
        js_mu_pair.contains("pod_init_ref"),
        "shared borrow of struct containing MaybeUninit fields MUST keep pod_init_ref:\n{js_mu_pair}"
    );

    // Negative 3 (`generic-array` soundness): `&mut *raw_ptr` (`mutable: true`) on unknown raw
    // pointer MUST keep `pod_init_ref`!
    let js_mut_pair = lower_deref_borrow(
        &fix,
        DerefBorrowCase {
            name: "mut_pair",
            ptr_ty: T_PTR_PAIR,
            ref_ty: T_REF_MUT_PAIR,
            mutable: true,
            observe_addr: false,
        },
    );
    assert!(
        js_mut_pair.contains("pod_init_ref"),
        "mutable borrow of unknown raw pointer MUST keep pod_init_ref:\n{js_mut_pair}"
    );

    // Positive 2: `track_addr == true` on unknown raw pointer in ReleaseSpeed guards `pod_init_slot`
    // with inline `=== undefined` check instead of calling unconditionally.
    let js_addr_pair = lower_deref_borrow(
        &fix,
        DerefBorrowCase {
            name: "addr_pair",
            ptr_ty: T_PTR_PAIR,
            ref_ty: T_REF_PAIR,
            mutable: false,
            observe_addr: true,
        },
    );
    assert!(
        js_addr_pair.contains("pod_init_slot") && js_addr_pair.contains("undefined"),
        "addr-tracked borrow of unknown raw pointer must inline-guard pod_init_slot in ReleaseSpeed:\n{js_addr_pair}"
    );

    assert_packed_mut_and_mu_cast_in_node(&fix);
}
