use std::collections::{BTreeMap, BTreeSet};

use mires_marker_abi::descriptor::{
    BindingRoot, Descriptor, JsOp, MemberRoot, ModuleSpecifier, ReturnKind,
};
use mires_marker_abi::host::HostIntrinsic;
use mires_object::index_vec::IndexVec;
use mires_object::jir::StrId;

use crate::analysis::heap::HeapPlan;
use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::interns::Interns;
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    BlockTarget, CallLikeThrowingOpKind, Func, OpKind, PreAbi, Proj, RBlockId, RCallee, RTerm,
    Root, SwitchCase, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue, GlobalReference, HostPayload,
    ItemId, StandardOperation, TypeId, UnaryOp,
};
use crate::jir::types::{
    AdtKind, EnumMeta, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntFacts, IntWidth,
    JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate,
    StructMeta, TransparentField, TypeDescriptor, TypeKind, VariantIdx,
};
use crate::lower::js::host::ItemIndex;
use crate::opt::memo_slots::call_host_intrinsic;

use super::common::*;
use super::zero_copy::*;
use super::*;

use std::sync::Arc;

use crate::item::{AllocatorProvider, ItemMap, LinkJir, Linkage, OptimizationInfo};
use crate::jir::origin::OriginTable;
use crate::jir::repr::FuncBuilder;
use crate::jir::semantic::{
    AbiSignature, BasicBlock, BinaryOp, Body, BodySemantic, FnBody, Signature, Terminator,
};
use crate::jir::summary::{ItemClass, ItemSummary, PhysicalSummary};
use crate::lower::js::host::ItemEntry;

const O: OriginId = OriginId(0);
const UNIT: TypeId = TypeId(1);
const BOOL: TypeId = TypeId(2);
const U32: TypeId = TypeId(3);
const JS_VAL: TypeId = TypeId(4);
const CB_CLOSURE: TypeId = TypeId(5);
const EVENT_WRAPPER_CLOS: TypeId = TypeId(6);
const BOX_REF_CLOS: TypeId = TypeId(7);

fn base_interns() -> Interns {
    let mut interns = Interns::new();
    let plain_js = |id: TypeId, int: Option<IntFacts>| JsFacts {
        shape: int.map_or(JsShape::Plain, JsShape::Int),
        ..JsFacts::plain(id)
    };
    interns.intern_type(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: plain_js(UNIT, None),
    });
    interns.intern_type(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: plain_js(BOOL, None),
    });
    interns.intern_type(TypeDescriptor {
        id: U32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(
            U32,
            Some(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
        ),
    });
    interns.intern_type(TypeDescriptor {
        id: JS_VAL,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 50,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: U32,
            }),
            peeled: U32,
            ..plain_js(U32, None)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: CB_CLOSURE,
        name: None,
        kind: TypeKind::Closure {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 60,
            },
            upvars: vec![U32],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: U32,
                offset: 0,
            }])),
            ..plain_js(CB_CLOSURE, None)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: EVENT_WRAPPER_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 61,
            },
            upvars: vec![JS_VAL],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: JS_VAL,
                offset: 0,
            }])),
            ..plain_js(EVENT_WRAPPER_CLOS, None)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: BOX_REF_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 62,
            },
            upvars: vec![U32],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: U32,
                offset: 0,
            }])),
            ..plain_js(BOX_REF_CLOS, None)
        },
    });
    interns
}

fn encode_extern(module: &str, name: &str) -> Vec<u8> {
    let encoded = Descriptor {
        op: JsOp::Call {
            root: BindingRoot::Module(ModuleSpecifier::new(module).unwrap()),
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: name.to_owned(),
        slots: BTreeMap::new(),
    }
    .encode();
    encoded
        .strip_prefix(mires_marker_abi::descriptor::PREFIX)
        .unwrap()
        .as_bytes()
        .to_vec()
}

fn mk_item(name: &str, id: ItemId, interns: &Interns, refs: &[&str]) -> LinkItem {
    let mut it_interns = interns.clone();
    let path_id = it_interns.intern_str("test.rs");
    let shared = Arc::new(it_interns);
    let body = Body::Function(FnBody {
        item: id,
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            abi: AbiSignature::default(),
            arguments: Vec::new(),
            result: UNIT,
        },
        locals: IndexVec::new(),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Return,
        }]),
    });
    let hash = crate::jir::summary::semantic_hash(&body, &shared);
    let physical = PhysicalSummary::of(&body, &shared.types, hash);
    let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
        .with_hashes(hash, hash)
        .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
        .with_physical(physical)
        .with_linkage(Linkage::internal())
        .with_class(ItemClass::AGGREGATE);
    LinkItem {
        name: JsName::from(name),
        kind: ItemKind::Fn,
        js: String::new(),
        refs: refs.iter().map(|r| JsName::from(*r)).collect(),
        linkage: Linkage::internal(),
        zombies: Vec::new(),
        debug_path: name.to_owned(),
        crate_name: "app".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        jir: LinkJir::from_decoded(summary, body, OriginTable::empty(path_id), shared),
        optimization: OptimizationInfo::default(),
        allocator_provider: AllocatorProvider::Unknown,
    }
}

fn mk_id(h: u64) -> ItemId {
    ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: h,
        },
        instantiation: 0,
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end positive and negative custom-hook memoization IR fixture"
)]
fn custom_hook_memoizes_render_pure_boxref_and_skips_mutating_callee() {
    let mut interns = base_interns();
    let use_state_bytes = interns.intern_bytes(&encode_extern("react", "useState"));
    let s_boxref = interns.intern_str("mires.host.boxref");
    let s_boxmut = interns.intern_str("mires.host.boxmut");
    let s_dummy = interns.intern_str("dummy");
    let s_rank = interns.intern_str("rank");
    let s_mut_helper = interns.intern_str("mut_helper");

    // 1. Render-pure non-trivial helper `rank(x: u32) -> u32` (has a branch).
    let rank_id = mk_id(101);
    let mut rb = FuncBuilder::new(
        rank_id,
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![U32],
            result: U32,
        },
    );
    let re = FuncBuilder::ENTRY;
    let rx = rb.param(U32, O);
    let r_then = rb.block();
    let r_else = rb.block();
    rb.terminate(
        re,
        RTerm::Switch {
            scrut: rx,
            scrut_ty: U32,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget {
                    block: r_then,
                    args: Vec::new(),
                },
            }],
            default: BlockTarget {
                block: r_else,
                args: Vec::new(),
            },
        },
    );
    let c1 = rb.op(
        r_then,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    rb.terminate(r_then, RTerm::Return(Some(c1)));
    let sum = rb.op(
        r_else,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: rx,
            r: rx,
            ty: U32,
        },
        U32,
        O,
    );
    rb.terminate(r_else, RTerm::Return(Some(sum)));
    let rank_fn = rb
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("rank verifies");

    // 2. Closure body for `items.with(|_list| rank(desk))`.
    let clos_id = ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: 62,
        },
        instantiation: BOX_REF_CLOS.0,
    };
    let mut cb = FuncBuilder::new(
        clos_id,
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![BOX_REF_CLOS, U32],
            result: U32,
        },
    );
    let ce = FuncBuilder::ENTRY;
    let c_env = cb.param(BOX_REF_CLOS, O);
    let _c_list = cb.param(U32, O);
    let c_desk = cb.op(
        ce,
        OpKind::Field {
            base: c_env,
            variant: None,
            field: 0,
        },
        U32,
        O,
    );
    let c_out = cb.op(
        ce,
        OpKind::Call {
            callee: RCallee::Direct {
                item: rank_id,
                link_name: s_rank,
            },
            args: vec![c_desk],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        U32,
        O,
    );
    cb.terminate(ce, RTerm::Return(Some(c_out)));
    let clos_fn = cb
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("clos verifies");

    // 3. Custom hook `use_ranked(items: HostBox, desk: u32) -> u32` calling `useState` +
    //    `items.with(|_| rank(desk))` (NO `c(N)` yet!).
    let hook_id = mk_id(102);
    let mut hb = FuncBuilder::new(
        hook_id,
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![JS_VAL, U32],
            result: U32,
        },
    );
    let he = FuncBuilder::ENTRY;
    let h_items = hb.param(JS_VAL, O);
    let h_desk = hb.param(U32, O);
    let _st = hb.op(
        he,
        OpKind::Call {
            callee: RCallee::Direct {
                item: mk_id(200),
                link_name: s_dummy,
            },
            args: vec![h_desk],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(use_state_bytes)),
        },
        JS_VAL,
        O,
    );
    let clos_agg = hb.op(
        he,
        OpKind::Aggregate {
            ty: BOX_REF_CLOS,
            variant: 0,
            active_field: None,
            fields: vec![h_desk],
        },
        BOX_REF_CLOS,
        O,
    );
    let ranked = hb.op(
        he,
        OpKind::Call {
            callee: RCallee::Direct {
                item: mk_id(201),
                link_name: s_dummy,
            },
            args: vec![h_items, clos_agg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section: s_boxref,
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 201,
                },
                helpers: Vec::new(),
            }),
        },
        U32,
        O,
    );
    hb.terminate(he, RTerm::Return(Some(ranked)));
    let hook_fn = hb
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("hook verifies");

    // 4. Negative: mutating helper `mut_helper(b: HostBox) -> u32` calls `BoxMut` -> MUST NOT
    //    be memoized inside `use_mutating`!
    let mut_id = mk_id(103);
    let mut mb = FuncBuilder::new(
        mut_id,
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![JS_VAL],
            result: U32,
        },
    );
    let me = FuncBuilder::ENTRY;
    let mb_box = mb.param(JS_VAL, O);
    let mc0 = mb.op(
        me,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    let m_out = mb.op(
        me,
        OpKind::Call {
            callee: RCallee::Direct {
                item: mk_id(202),
                link_name: s_dummy,
            },
            args: vec![mb_box, mc0],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section: s_boxmut,
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 202,
                },
                helpers: Vec::new(),
            }),
        },
        U32,
        O,
    );
    mb.terminate(me, RTerm::Return(Some(m_out)));
    let mut_fn = mb
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("mut verifies");

    let bad_hook_id = mk_id(104);
    let mut bhb = FuncBuilder::new(
        bad_hook_id,
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![JS_VAL],
            result: U32,
        },
    );
    let bhe = FuncBuilder::ENTRY;
    let bh_box = bhb.param(JS_VAL, O);
    let _bh_st = bhb.op(
        bhe,
        OpKind::Call {
            callee: RCallee::Direct {
                item: mk_id(200),
                link_name: s_dummy,
            },
            args: vec![bh_box],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(use_state_bytes)),
        },
        JS_VAL,
        O,
    );
    let bh_res = bhb.op(
        bhe,
        OpKind::Call {
            callee: RCallee::Direct {
                item: mut_id,
                link_name: s_mut_helper,
            },
            args: vec![bh_box],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        U32,
        O,
    );
    bhb.terminate(bhe, RTerm::Return(Some(bh_res)));
    let bad_hook_fn = bhb
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("bad_hook verifies");

    let mut items_idx = ItemIndex::new();
    items_idx.insert(
        clos_id,
        ItemEntry {
            name: "boxref_clos".to_owned(),
            params: Some(2),
            result: Some(U32),
            arguments: vec![BOX_REF_CLOS, U32],
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );

    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("rank"),
        mk_item("rank", rank_id, &interns, &[]),
    );
    table.insert(
        JsName::from("boxref_clos"),
        mk_item("boxref_clos", clos_id, &interns, &["rank"]),
    );
    table.insert(
        JsName::from("use_ranked"),
        mk_item("use_ranked", hook_id, &interns, &["boxref_clos"]),
    );
    table.insert(
        JsName::from("mut_helper"),
        mk_item("mut_helper", mut_id, &interns, &[]),
    );
    table.insert(
        JsName::from("use_mutating"),
        mk_item("use_mutating", bad_hook_id, &interns, &["mut_helper"]),
    );

    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::from("rank"), Ok(rank_fn));
    funcs.insert(JsName::from("boxref_clos"), Ok(clos_fn));
    funcs.insert(JsName::from("use_ranked"), Ok(hook_fn));
    funcs.insert(JsName::from("mut_helper"), Ok(mut_fn));
    funcs.insert(JsName::from("use_mutating"), Ok(bad_hook_fn));
    let mut live: BTreeSet<JsName> = table.keys().cloned().collect();
    let heap = HeapPlan::default();
    assert!(
        run(&mut table, &mut funcs, &live, &items_idx, &heap)
            .touched
            .is_empty(),
        "custom hook memoization must fail closed when react/compiler-runtime::c is unprepared"
    );
    live.insert(JsName::new(mires_jsast::host::extern_import_name(
        "react/compiler-runtime",
        "c",
    )));

    let touched = run(&mut table, &mut funcs, &live, &items_idx, &heap).touched;
    assert!(
        touched.contains(&JsName::from("use_ranked")),
        "custom hook calling render-pure BoxRef must be memoized"
    );
    assert!(
        !touched.contains(&JsName::from("use_mutating")),
        "custom hook calling BoxMut helper must NOT be memoized"
    );
    let opt_hook = funcs
        .get(&JsName::from("use_ranked"))
        .unwrap()
        .as_ref()
        .unwrap();
    let opt_interns = table
        .get(&JsName::from("use_ranked"))
        .unwrap()
        .jir
        .interns()
        .unwrap();
    assert!(
        func_has_memo_cache(opt_hook, opt_interns),
        "memoized custom hook must allocate react/compiler-runtime::c(N)"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end positive and negative event-only Callback stabilization IR fixture"
)]
fn stabilizes_event_only_callback_and_refuses_when_passed_to_use_effect() {
    let mut interns = base_interns();
    let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
    let jsx_bytes = interns.intern_bytes(&encode_extern("react/jsx-runtime", "jsx"));
    let use_effect_bytes = interns.intern_bytes(&encode_extern("react", "useEffect"));
    let s_slotget = interns.intern_str("mires.host.slotget");
    let s_slotset = interns.intern_str("mires.host.slotset");
    let s_boxnew = interns.intern_str("mires.host.boxnew");
    let s_cb0 = interns.intern_str("mires.host.callback0");
    let s_objlit = interns.intern_str("mires.host.objlit");
    let s_arrlit = interns.intern_str("mires.host.arrlit");
    let s_dummy = interns.intern_str("dummy");

    let build_component = |pass_to_effect: bool, id_num: u64| -> VerifiedFunc<PreAbi> {
        let mut b = FuncBuilder::new(
            mk_id(id_num),
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![U32],
                result: JS_VAL,
            },
        );
        let e = FuncBuilder::ENTRY;
        let px = b.param(U32, O);
        let n2 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let arr = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(1),
                    link_name: s_dummy,
                },
                args: vec![n2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            O,
        );
        let dirty_bb = b.block();
        let clean_bb = b.block();
        let join_bb = b.block();
        let cb_join = b.block_param(join_bb, JS_VAL, O);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: px,
                scrut_ty: U32,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget {
                        block: clean_bb,
                        args: Vec::new(),
                    },
                }],
                default: BlockTarget {
                    block: dirty_bb,
                    args: Vec::new(),
                },
            },
        );
        // Dirty branch: `cb = BoxNew(Closure(px)); $[1] = cb; goto join(cb)`.
        let clos = b.op(
            dirty_bb,
            OpKind::Aggregate {
                ty: CB_CLOSURE,
                variant: 0,
                active_field: None,
                fields: vec![px],
            },
            CB_CLOSURE,
            O,
        );
        let cb_new = b.op(
            dirty_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(2),
                    link_name: s_dummy,
                },
                args: vec![clos],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_boxnew,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 2,
                    },
                    helpers: Vec::new(),
                }),
            },
            JS_VAL,
            O,
        );
        let s1_d = b.op(
            dirty_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.effect(
            dirty_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(3),
                    link_name: s_dummy,
                },
                args: vec![arr, s1_d, cb_new],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_slotset,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 3,
                    },
                    helpers: Vec::new(),
                }),
            },
            O,
        );
        b.terminate(
            dirty_bb,
            RTerm::Goto(BlockTarget {
                block: join_bb,
                args: vec![cb_new],
            }),
        );
        // Clean branch: `cb = $[1]; goto join(cb)`.
        let s1_c = b.op(
            clean_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let cb_old = b.op(
            clean_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4),
                    link_name: s_dummy,
                },
                args: vec![arr, s1_c],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_slotget,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 4,
                    },
                    helpers: Vec::new(),
                }),
            },
            JS_VAL,
            O,
        );
        b.terminate(
            clean_bb,
            RTerm::Goto(BlockTarget {
                block: join_bb,
                args: vec![cb_old],
            }),
        );
        // Join branch: either event-only `onClick: callback0(|| cb.emit)` in `jsx(...)`, or
        // ALSO passed into `useEffect(fn, [cb])` (negative!).
        if pass_to_effect {
            let deps_arr = b.op(
                join_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(5),
                        link_name: s_dummy,
                    },
                    args: vec![cb_join],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: s_arrlit,
                        def: DefinitionId {
                            crate_id: 0,
                            local_hash: 5,
                        },
                        helpers: Vec::new(),
                    }),
                },
                JS_VAL,
                O,
            );
            b.effect(
                join_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(6),
                        link_name: s_dummy,
                    },
                    args: vec![deps_arr],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(use_effect_bytes)),
                },
                O,
            );
        }
        let ev_clos = b.op(
            join_bb,
            OpKind::Aggregate {
                ty: EVENT_WRAPPER_CLOS,
                variant: 0,
                active_field: None,
                fields: vec![cb_join],
            },
            EVENT_WRAPPER_CLOS,
            O,
        );
        let js_fn = b.op(
            join_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(7),
                    link_name: s_dummy,
                },
                args: vec![ev_clos],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_cb0,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 7,
                    },
                    helpers: Vec::new(),
                }),
            },
            JS_VAL,
            O,
        );
        let props = b.op(
            join_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(8),
                    link_name: s_dummy,
                },
                args: vec![js_fn],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_objlit,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 8,
                    },
                    helpers: Vec::new(),
                }),
            },
            JS_VAL,
            O,
        );
        let el = b.op(
            join_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(9),
                    link_name: s_dummy,
                },
                args: vec![props],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(jsx_bytes)),
            },
            JS_VAL,
            O,
        );
        b.terminate(join_bb, RTerm::Return(Some(el)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("component verifies")
    };

    let ok_comp = build_component(false, 301);
    let bad_comp = build_component(true, 302);
    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("event_only_comp"),
        mk_item("event_only_comp", mk_id(301), &interns, &[]),
    );
    table.insert(
        JsName::from("effect_dep_comp"),
        mk_item("effect_dep_comp", mk_id(302), &interns, &[]),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::from("event_only_comp"), Ok(ok_comp));
    funcs.insert(JsName::from("effect_dep_comp"), Ok(bad_comp));
    let live: BTreeSet<JsName> = table.keys().cloned().collect();

    let touched = run(
        &mut table,
        &mut funcs,
        &live,
        &ItemIndex::new(),
        &HeapPlan::default(),
    )
    .touched;
    assert!(
        touched.contains(&JsName::from("event_only_comp")),
        "event-only Callback must stabilize to 2-arg BoxNew(val, $[slot])"
    );
    assert!(
        !touched.contains(&JsName::from("effect_dep_comp")),
        "Callback passed into useEffect deps MUST NOT be stabilized"
    );

    let stabilized = funcs
        .get(&JsName::from("event_only_comp"))
        .unwrap()
        .as_ref()
        .unwrap();
    let stab_interns = table
        .get(&JsName::from("event_only_comp"))
        .unwrap()
        .jir
        .interns()
        .unwrap();
    let has_2arg_boxnew = stabilized.blocks.iter().any(|blk| {
        blk.plain_ops.iter().any(|op| {
            call_host_intrinsic(op, stab_interns) == Some(HostIntrinsic::BoxNew)
                && matches!(&op.kind, OpKind::Call { args, .. } if args.len() == 2)
        })
    });
    assert!(
        has_2arg_boxnew,
        "stabilized component must rewrite BoxNew([clos]) -> BoxNew([clos, prev])"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end custom-hook BoxRef Option/Cell peeling and GC Vec RawToJs/RawFromJs memoization fixture"
)]
fn custom_hook_memoizes_boxref_option_cell_and_gc_vec_return_via_rawjs() {
    use crate::jir::types::VariantDescriptor;

    let mut interns = base_interns();
    let use_state_bytes = interns.intern_bytes(&encode_extern("react", "useState"));
    let s_boxref = interns.intern_str("mires.host.boxref");
    let s_dummy = interns.intern_str("dummy");
    let s_rank = interns.intern_str("rank_vec");
    let s_vec_as_slice = interns.intern_str("native_vec_as_slice");
    let s_use_ranked = interns.intern_str("use_ranked_gc");
    let s_use_ranked_mut = interns.intern_str("use_ranked_gc_mut");
    let s_name = interns.intern_str("ItemVec");

    const ITEM_VEC: TypeId = TypeId(20);
    const REF_ITEM_VEC: TypeId = TypeId(21);
    const MUT_REF_ITEM_VEC: TypeId = TypeId(22);
    const HOOK_PAIR: TypeId = TypeId(23);
    const REF_U32: TypeId = TypeId(24);
    const USER_CLOS: TypeId = TypeId(25);
    const OPT_USER_CLOS: TypeId = TypeId(26);
    const MUT_REF_OPT_CLOS: TypeId = TypeId(27);
    const ADAPTER_CLOS: TypeId = TypeId(28);
    const MUT_REF_ADAPTER_CLOS: TypeId = TypeId(29);
    const SLICE_U32: TypeId = TypeId(30);
    const REF_SLICE_U32: TypeId = TypeId(31);

    let plain_js = |id: TypeId| JsFacts::plain(id);
    interns.intern_type(TypeDescriptor {
        id: ITEM_VEC,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 200,
            },
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..plain_js(ITEM_VEC)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: REF_ITEM_VEC,
        name: None,
        kind: TypeKind::Reference {
            pointee: ITEM_VEC,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..plain_js(REF_ITEM_VEC)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: MUT_REF_ITEM_VEC,
        name: None,
        kind: TypeKind::Reference {
            pointee: ITEM_VEC,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..plain_js(MUT_REF_ITEM_VEC)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: HOOK_PAIR,
        name: None,
        kind: TypeKind::Tuple(vec![ITEM_VEC, JS_VAL]),
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: ITEM_VEC,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: JS_VAL,
                    offset: 12,
                },
            ])),
            ..plain_js(HOOK_PAIR)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: REF_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..plain_js(REF_U32)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: USER_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 205,
            },
            upvars: vec![REF_U32],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: REF_U32,
                offset: 0,
            }])),
            ..plain_js(USER_CLOS)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: OPT_USER_CLOS,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 206,
            },
            args: vec![USER_CLOS],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_name,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_name,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: USER_CLOS,
                            offset: 0,
                        }]),
                    },
                ]),
                tag_layout: crate::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..plain_js(OPT_USER_CLOS)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: MUT_REF_OPT_CLOS,
        name: None,
        kind: TypeKind::Reference {
            pointee: OPT_USER_CLOS,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..plain_js(MUT_REF_OPT_CLOS)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: ADAPTER_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 208,
            },
            upvars: vec![MUT_REF_OPT_CLOS],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: MUT_REF_OPT_CLOS,
                offset: 0,
            }])),
            ..plain_js(ADAPTER_CLOS)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: MUT_REF_ADAPTER_CLOS,
        name: None,
        kind: TypeKind::Reference {
            pointee: ADAPTER_CLOS,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..plain_js(MUT_REF_ADAPTER_CLOS)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: SLICE_U32,
        name: None,
        kind: TypeKind::Slice(U32),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(SLICE_U32),
    });
    interns.intern_type(TypeDescriptor {
        id: REF_SLICE_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: SLICE_U32,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(REF_SLICE_U32),
    });

    // 1. Render-pure non-trivial `rank_vec(desk: u32) -> ItemVec` (with a branch).
    let rank_id = mk_id(401);
    let mut rb = FuncBuilder::new(
        rank_id,
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![U32],
            result: ITEM_VEC,
        },
    );
    let re = FuncBuilder::ENTRY;
    let rx = rb.param(U32, O);
    let r_then = rb.block();
    let r_else = rb.block();
    rb.terminate(
        re,
        RTerm::Switch {
            scrut: rx,
            scrut_ty: U32,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget::bare(r_then),
            }],
            default: BlockTarget::bare(r_else),
        },
    );
    let v1 = rb.op(
        r_then,
        OpKind::Aggregate {
            ty: ITEM_VEC,
            variant: 0,
            active_field: None,
            fields: vec![rx],
        },
        ITEM_VEC,
        O,
    );
    rb.terminate(r_then, RTerm::Return(Some(v1)));
    let sum = rb.op(
        r_else,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: rx,
            r: rx,
            ty: U32,
        },
        U32,
        O,
    );
    let v2 = rb.op(
        r_else,
        OpKind::Aggregate {
            ty: ITEM_VEC,
            variant: 0,
            active_field: None,
            fields: vec![sum],
        },
        ITEM_VEC,
        O,
    );
    rb.terminate(r_else, RTerm::Return(Some(v2)));
    let rank_fn = rb
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("rank_vec verifies");

    // 2. `HostBox::with_ref` `FnMut` adapter closure taking `&mut AdapterClos` with a diverging
    //    panic arm (`None` branch -> `Throw`) and a returning `Some` arm reading `&desk`.
    let adapter_id = ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: 208,
        },
        instantiation: ADAPTER_CLOS.0,
    };
    let mut ab = FuncBuilder::new(
        adapter_id,
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![MUT_REF_ADAPTER_CLOS, U32],
            result: ITEM_VEC,
        },
    );
    let ae = FuncBuilder::ENTRY;
    let a_self = ab.param(MUT_REF_ADAPTER_CLOS, O);
    let _a_list = ab.param(U32, O);
    let a_env = ab.op(ae, OpKind::Deref(a_self), ADAPTER_CLOS, O);
    let a_slot_ptr = ab.op(
        ae,
        OpKind::Field {
            base: a_env,
            variant: None,
            field: 0,
        },
        MUT_REF_OPT_CLOS,
        O,
    );
    let a_opt = ab.op(ae, OpKind::Deref(a_slot_ptr), OPT_USER_CLOS, O);
    let a_none = ab.op(
        ae,
        OpKind::Aggregate {
            ty: OPT_USER_CLOS,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        OPT_USER_CLOS,
        O,
    );
    ab.effect(
        ae,
        OpKind::StoreThrough {
            ptr: a_slot_ptr,
            v: a_none,
        },
        O,
    );
    let a_discr = ab.op(ae, OpKind::Discriminant(a_opt), U32, O);
    let a_some_bb = ab.block();
    let a_panic_bb = ab.block();
    ab.terminate(
        ae,
        RTerm::Switch {
            scrut: a_discr,
            scrut_ty: U32,
            cases: vec![SwitchCase {
                value: 1,
                target: BlockTarget::bare(a_some_bb),
            }],
            default: BlockTarget::bare(a_panic_bb),
        },
    );
    ab.terminate(a_panic_bb, RTerm::Throw(None));
    let a_user_clos = ab.op(
        a_some_bb,
        OpKind::Field {
            base: a_opt,
            variant: Some(1),
            field: 0,
        },
        USER_CLOS,
        O,
    );
    let a_desk_ref = ab.op(
        a_some_bb,
        OpKind::Field {
            base: a_user_clos,
            variant: None,
            field: 0,
        },
        REF_U32,
        O,
    );
    let a_desk = ab.op(a_some_bb, OpKind::Deref(a_desk_ref), U32, O);
    let a_res = ab.op(
        a_some_bb,
        OpKind::Call {
            callee: RCallee::Direct {
                item: rank_id,
                link_name: s_rank,
            },
            args: vec![a_desk],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        ITEM_VEC,
        O,
    );
    ab.terminate(a_some_bb, RTerm::Return(Some(a_res)));
    let adapter_fn = ab
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("adapter verifies");

    // 3. Custom hook `use_ranked_gc(items, desk) -> (ItemVec, JsValue)` with
    //    `desk_cell -> &desk -> UserClos -> Option::Some -> slot_cell -> &mut slot_cell -> AdapterClos -> BoxRef`.
    let build_hook = |id_num: u64| -> VerifiedFunc<PreAbi> {
        let mut hb = FuncBuilder::new(
            mk_id(id_num),
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL, U32],
                result: HOOK_PAIR,
            },
        );
        let he = FuncBuilder::ENTRY;
        let h_items = hb.param(JS_VAL, O);
        let h_desk = hb.param(U32, O);
        let setter = hb.op(
            he,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(410),
                    link_name: s_dummy,
                },
                args: vec![h_desk],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(use_state_bytes)),
            },
            JS_VAL,
            O,
        );
        let desk_cell = hb.cell(U32, true, O);
        hb.effect(he, OpKind::CellAlloc(desk_cell), O);
        hb.effect(
            he,
            OpKind::CellStore {
                cell: desk_cell,
                v: h_desk,
            },
            O,
        );
        let desk_ref = hb.op(
            he,
            OpKind::BorrowView {
                root: Root::Cell(desk_cell),
                path: Vec::new(),
                mutable: false,
            },
            REF_U32,
            O,
        );
        let uclos = hb.op(
            he,
            OpKind::Aggregate {
                ty: USER_CLOS,
                variant: 0,
                active_field: None,
                fields: vec![desk_ref],
            },
            USER_CLOS,
            O,
        );
        let opt_clos = hb.op(
            he,
            OpKind::Aggregate {
                ty: OPT_USER_CLOS,
                variant: 1,
                active_field: None,
                fields: vec![uclos],
            },
            OPT_USER_CLOS,
            O,
        );
        let slot_cell = hb.cell(OPT_USER_CLOS, false, O);
        hb.effect(he, OpKind::CellAlloc(slot_cell), O);
        hb.effect(
            he,
            OpKind::CellStore {
                cell: slot_cell,
                v: opt_clos,
            },
            O,
        );
        let slot_mut = hb.op(
            he,
            OpKind::BorrowView {
                root: Root::Cell(slot_cell),
                path: Vec::new(),
                mutable: true,
            },
            MUT_REF_OPT_CLOS,
            O,
        );
        let adapter = hb.op(
            he,
            OpKind::Aggregate {
                ty: ADAPTER_CLOS,
                variant: 0,
                active_field: None,
                fields: vec![slot_mut],
            },
            ADAPTER_CLOS,
            O,
        );
        let top = hb.op(
            he,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(411),
                    link_name: s_dummy,
                },
                args: vec![h_items, adapter],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_boxref,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 411,
                    },
                    helpers: Vec::new(),
                }),
            },
            ITEM_VEC,
            O,
        );
        let pair = hb.op(
            he,
            OpKind::Aggregate {
                ty: HOOK_PAIR,
                variant: 0,
                active_field: None,
                fields: vec![top, setter],
            },
            HOOK_PAIR,
            O,
        );
        hb.terminate(he, RTerm::Return(Some(pair)));
        hb.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("hook verifies")
    };

    // 4. Read-only caller vs mutating caller of the custom hook.
    let build_caller = |hook_sym: StrId, hook_id: ItemId, mutates_vec: bool, id_num: u64| {
        let mut cb = FuncBuilder::new(
            mk_id(id_num),
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL, U32],
                result: JS_VAL,
            },
        );
        let ce = FuncBuilder::ENTRY;
        let p_items = cb.param(JS_VAL, O);
        let p_desk = cb.param(U32, O);
        let pair = cb.op(
            ce,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: hook_id,
                    link_name: hook_sym,
                },
                args: vec![p_items, p_desk],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            HOOK_PAIR,
            O,
        );
        let top = cb.op(
            ce,
            OpKind::Field {
                base: pair,
                variant: None,
                field: 0,
            },
            ITEM_VEC,
            O,
        );
        let setter = cb.op(
            ce,
            OpKind::Field {
                base: pair,
                variant: None,
                field: 1,
            },
            JS_VAL,
            O,
        );
        let top_cell = cb.cell(ITEM_VEC, false, O);
        cb.effect(ce, OpKind::CellAlloc(top_cell), O);
        cb.effect(
            ce,
            OpKind::CellStore {
                cell: top_cell,
                v: top,
            },
            O,
        );
        if mutates_vec {
            let _mut_ref = cb.op(
                ce,
                OpKind::BorrowView {
                    root: Root::Cell(top_cell),
                    path: Vec::new(),
                    mutable: true,
                },
                MUT_REF_ITEM_VEC,
                O,
            );
        } else {
            let ro_ref = cb.op(
                ce,
                OpKind::BorrowView {
                    root: Root::Cell(top_cell),
                    path: Vec::new(),
                    mutable: false,
                },
                REF_ITEM_VEC,
                O,
            );
            let _sl = cb.op(
                ce,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(420),
                        link_name: s_vec_as_slice,
                    },
                    args: vec![ro_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
                },
                REF_SLICE_U32,
                O,
            );
        }
        cb.effect(
            ce,
            OpKind::Drop {
                root: Root::Cell(top_cell),
                path: Vec::new(),
                glue: DropGlue::None,
            },
            O,
        );
        cb.terminate(ce, RTerm::Return(Some(setter)));
        cb.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("caller verifies")
    };

    let hook_ok = build_hook(402);
    let hook_mut = build_hook(403);
    let caller_ok = build_caller(s_use_ranked, mk_id(402), false, 404);
    let caller_mut = build_caller(s_use_ranked_mut, mk_id(403), true, 405);

    let mut items_idx = ItemIndex::new();
    items_idx.insert(
        adapter_id,
        ItemEntry {
            name: "adapter_clos".to_owned(),
            params: Some(2),
            result: Some(ITEM_VEC),
            arguments: vec![MUT_REF_ADAPTER_CLOS, U32],
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );

    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("rank_vec"),
        mk_item("rank_vec", rank_id, &interns, &[]),
    );
    table.insert(
        JsName::from("adapter_clos"),
        mk_item("adapter_clos", adapter_id, &interns, &["rank_vec"]),
    );
    table.insert(
        JsName::from("use_ranked_gc"),
        mk_item("use_ranked_gc", mk_id(402), &interns, &["adapter_clos"]),
    );
    table.insert(
        JsName::from("use_ranked_gc_mut"),
        mk_item("use_ranked_gc_mut", mk_id(403), &interns, &["adapter_clos"]),
    );
    table.insert(
        JsName::from("ro_comp"),
        mk_item("ro_comp", mk_id(404), &interns, &["use_ranked_gc"]),
    );
    table.insert(
        JsName::from("mut_comp"),
        mk_item("mut_comp", mk_id(405), &interns, &["use_ranked_gc_mut"]),
    );

    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::from("rank_vec"), Ok(rank_fn));
    funcs.insert(JsName::from("adapter_clos"), Ok(adapter_fn));
    funcs.insert(JsName::from("use_ranked_gc"), Ok(hook_ok));
    funcs.insert(JsName::from("use_ranked_gc_mut"), Ok(hook_mut));
    funcs.insert(JsName::from("ro_comp"), Ok(caller_ok));
    funcs.insert(JsName::from("mut_comp"), Ok(caller_mut));
    let mut live: BTreeSet<JsName> = table.keys().cloned().collect();
    live.insert(JsName::new(mires_jsast::host::extern_import_name(
        "react/compiler-runtime",
        "c",
    )));

    let touched = run(
        &mut table,
        &mut funcs,
        &live,
        &items_idx,
        &HeapPlan::default(),
    )
    .touched;
    assert!(
        touched.contains(&JsName::from("use_ranked_gc")),
        "custom hook returning read-only GC Vec via Option/Cell BoxRef must be memoized"
    );
    assert!(
        !touched.contains(&JsName::from("use_ranked_gc_mut")),
        "custom hook whose GC Vec return is mutably borrowed by caller MUST NOT be memoized"
    );

    let opt_hook = funcs
        .get(&JsName::from("use_ranked_gc"))
        .unwrap()
        .as_ref()
        .unwrap();
    let opt_interns = table
        .get(&JsName::from("use_ranked_gc"))
        .unwrap()
        .jir
        .interns()
        .unwrap();
    let has_rawtojs = opt_hook.blocks.iter().any(|b| {
        b.plain_ops
            .iter()
            .any(|op| call_host_intrinsic(op, opt_interns) == Some(HostIntrinsic::RawToJs))
    });
    let has_rawfromjs = opt_hook.blocks.iter().any(|b| {
        b.plain_ops
            .iter()
            .any(|op| call_host_intrinsic(op, opt_interns) == Some(HostIntrinsic::RawFromJs))
    });
    assert!(
        has_rawtojs && has_rawfromjs,
        "GC Vec memoization must use zero-copy RawToJs and RawFromJs"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "positive (Props+BoxRef+KeyedCache+direct element) and negative (Props->useEffect, sync BoxRef) Callback stabilization fixture"
)]
fn stabilizes_callback_through_props_boxref_keyed_cache_and_rejects_unsafe() {
    let mut interns = base_interns();
    let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
    let use_effect_bytes = interns.intern_bytes(&encode_extern("react", "useEffect"));
    let s_slotget = interns.intern_str("mires.host.slotget");
    let s_slotset = interns.intern_str("mires.host.slotset");
    let s_propget = interns.intern_str("mires.host.propget");
    let s_stricteq = interns.intern_str("mires.host.stricteq");
    let s_isundef = interns.intern_str("mires.host.isundefined");
    let s_null = interns.intern_str("mires.host.null");
    let s_boxnew = interns.intern_str("mires.host.boxnew");
    let s_boxref = interns.intern_str("mires.host.boxref");
    let s_cb1 = interns.intern_str("mires.host.callback1");
    let s_objlit = interns.intern_str("mires.host.objlit");
    let s_arrlit = interns.intern_str("mires.host.arrlit");
    let s_dummy = interns.intern_str("dummy");
    let s_action_cached = interns.intern_str("action_row_keyed_cached");
    let s_action_row = interns.intern_str("action_row");
    let s_effect_child = interns.intern_str("effect_child");
    let s_k_g = interns.intern_str("g");
    let s_k_a = interns.intern_str("a");
    let s_k_ag = interns.intern_str("ag");
    let s_k_dc = interns.intern_str("dc");
    let s_k_m = interns.intern_str("m");
    let s_k_onclick = interns.intern_str("onClick");
    let s_k_typeof = interns.intern_str("$$typeof");
    let s_k_type = interns.intern_str("type");
    let s_k_key = interns.intern_str("key");
    let s_k_ref = interns.intern_str("ref");
    let s_k_props = interns.intern_str("props");

    const STR_TY: TypeId = TypeId(40);
    const REF_STR: TypeId = TypeId(41);
    const CB_WRAP: TypeId = TypeId(42);
    const PROPS_ROW: TypeId = TypeId(43);
    const LIST_CLOS: TypeId = TypeId(44);
    const ACTION_EV_CLOS: TypeId = TypeId(45);
    const SYNC_CLOS: TypeId = TypeId(46);

    let plain_js = |id: TypeId| JsFacts::plain(id);
    interns.intern_type(TypeDescriptor {
        id: STR_TY,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: plain_js(STR_TY),
    });
    interns.intern_type(TypeDescriptor {
        id: REF_STR,
        name: None,
        kind: TypeKind::Reference {
            pointee: STR_TY,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(REF_STR),
    });
    // Non-transparent `struct Callback(HostHandle, PhantomData)` (matches real `mires-react`).
    interns.intern_type(TypeDescriptor {
        id: CB_WRAP,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 440,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_dummy,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: JS_VAL,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: UNIT,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..plain_js(CB_WRAP)
        },
    });
    // Multi-field `__MiresProps_ActionRow { id: u32, on_bump: Callback }`.
    interns.intern_type(TypeDescriptor {
        id: PROPS_ROW,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 441,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_dummy,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: CB_WRAP,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..plain_js(PROPS_ROW)
        },
    });
    // `items.with` list closure capturing `(kc_arr: JsValue, on_bump: Callback)`.
    interns.intern_type(TypeDescriptor {
        id: LIST_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 442,
            },
            upvars: vec![JS_VAL, CB_WRAP],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: JS_VAL,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: CB_WRAP,
                    offset: 4,
                },
            ])),
            ..plain_js(LIST_CLOS)
        },
    });
    // `ActionRow` button `on_click` closure capturing `(id: u32, on_bump: Callback)`.
    interns.intern_type(TypeDescriptor {
        id: ACTION_EV_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 443,
            },
            upvars: vec![U32, CB_WRAP],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: CB_WRAP,
                    offset: 4,
                },
            ])),
            ..plain_js(ACTION_EV_CLOS)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: SYNC_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 444,
            },
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::zst(),
        js: plain_js(SYNC_CLOS),
    });

    let marker = |sec: StrId, args: Vec<ValueId>, salt: u64| OpKind::Call {
        callee: RCallee::Direct {
            item: mk_id(salt),
            link_name: s_dummy,
        },
        args,
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Host(HostPayload::Marker {
            section: sec,
            def: DefinitionId {
                crate_id: 0,
                local_hash: salt,
            },
            helpers: Vec::new(),
        }),
    };

    // 1. `action_row(id: u32, on_bump: Callback) -> Element` building a direct React 19
    //    element literal `{ $$typeof, type, key, ref, props: { onClick: Callback1(clos) } }`.
    let action_row_id = mk_id(501);
    let mut arb = FuncBuilder::new(
        action_row_id,
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![U32, CB_WRAP],
            result: JS_VAL,
        },
    );
    let are = FuncBuilder::ENTRY;
    let ar_id = arb.param(U32, O);
    let ar_cb = arb.param(CB_WRAP, O);
    let ev_clos = arb.op(
        are,
        OpKind::Aggregate {
            ty: ACTION_EV_CLOS,
            variant: 0,
            active_field: None,
            fields: vec![ar_id, ar_cb],
        },
        ACTION_EV_CLOS,
        O,
    );
    let jsfn = arb.op(are, marker(s_cb1, vec![ev_clos], 510), JS_VAL, O);
    let k_onclick = arb.op(are, OpKind::Const(ConstTree::Str(s_k_onclick)), REF_STR, O);
    let btn_props = arb.op(are, marker(s_objlit, vec![k_onclick, jsfn], 511), JS_VAL, O);
    let k_typeof = arb.op(are, OpKind::Const(ConstTree::Str(s_k_typeof)), REF_STR, O);
    let k_type = arb.op(are, OpKind::Const(ConstTree::Str(s_k_type)), REF_STR, O);
    let k_key = arb.op(are, OpKind::Const(ConstTree::Str(s_k_key)), REF_STR, O);
    let k_ref = arb.op(are, OpKind::Const(ConstTree::Str(s_k_ref)), REF_STR, O);
    let k_props = arb.op(are, OpKind::Const(ConstTree::Str(s_k_props)), REF_STR, O);
    let v_null = arb.op(are, marker(s_null, Vec::new(), 512), JS_VAL, O);
    let el = arb.op(
        are,
        marker(
            s_objlit,
            vec![
                k_typeof, v_null, k_type, v_null, k_key, v_null, k_ref, v_null, k_props, btn_props,
            ],
            513,
        ),
        JS_VAL,
        O,
    );
    arb.terminate(are, RTerm::Return(Some(el)));
    let action_row_fn = arb
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("action_row verifies");

    // 2. `action_row_keyed_cached(kc_arr: JsValue, props: PropsRow) -> Element`:
    //    reads `prev = kc_arr[0]`, checks `prev[2] === props.on_bump.0`, renders `action_row`,
    //    stores `kc_arr[0] = [el, props.id, props.on_bump.0]`.
    let cached_id = mk_id(502);
    let mut acb = FuncBuilder::new(
        cached_id,
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![JS_VAL, PROPS_ROW],
            result: JS_VAL,
        },
    );
    let ace = FuncBuilder::ENTRY;
    let ac_arr = acb.param(JS_VAL, O);
    let ac_props = acb.param(PROPS_ROW, O);
    let c0 = acb.op(
        ace,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    let c2 = acb.op(
        ace,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    let prev = acb.op(ace, marker(s_slotget, vec![ac_arr, c0], 520), JS_VAL, O);
    let _u = acb.op(ace, marker(s_isundef, vec![prev], 521), BOOL, O);
    let prev_el = acb.op(ace, marker(s_slotget, vec![prev, c0], 522), JS_VAL, O);
    let prev_cb = acb.op(ace, marker(s_slotget, vec![prev, c2], 523), JS_VAL, O);
    let prop_id = acb.op(
        ace,
        OpKind::Field {
            base: ac_props,
            variant: None,
            field: 0,
        },
        U32,
        O,
    );
    let prop_cb = acb.op(
        ace,
        OpKind::Field {
            base: ac_props,
            variant: None,
            field: 1,
        },
        CB_WRAP,
        O,
    );
    let prop_cb_raw = acb.op(
        ace,
        OpKind::Field {
            base: prop_cb,
            variant: None,
            field: 0,
        },
        JS_VAL,
        O,
    );
    let _eq = acb.op(
        ace,
        marker(s_stricteq, vec![prev_cb, prop_cb_raw], 524),
        BOOL,
        O,
    );
    let new_el = acb.op(
        ace,
        OpKind::Call {
            callee: RCallee::Direct {
                item: action_row_id,
                link_name: s_action_row,
            },
            args: vec![prop_id, prop_cb],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        JS_VAL,
        O,
    );
    let entry = acb.op(
        ace,
        marker(s_arrlit, vec![new_el, prev_el, prop_cb_raw], 525),
        JS_VAL,
        O,
    );
    acb.effect(ace, marker(s_slotset, vec![ac_arr, c0, entry], 526), O);
    acb.terminate(ace, RTerm::Return(Some(new_el)));
    let action_cached_fn = acb
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("action_cached verifies");

    // 3. `list_clos(env: ListClos, item_id: u32) -> Element` invoked via `BoxRef(items, clos)`.
    let list_clos_id = ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: 442,
        },
        instantiation: LIST_CLOS.0,
    };
    let mut lcb = FuncBuilder::new(
        list_clos_id,
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![LIST_CLOS, U32],
            result: JS_VAL,
        },
    );
    let lce = FuncBuilder::ENTRY;
    let lc_env = lcb.param(LIST_CLOS, O);
    let lc_id = lcb.param(U32, O);
    let lc_arr = lcb.op(
        lce,
        OpKind::Field {
            base: lc_env,
            variant: None,
            field: 0,
        },
        JS_VAL,
        O,
    );
    let lc_cb = lcb.op(
        lce,
        OpKind::Field {
            base: lc_env,
            variant: None,
            field: 1,
        },
        CB_WRAP,
        O,
    );
    let props = lcb.op(
        lce,
        OpKind::Aggregate {
            ty: PROPS_ROW,
            variant: 0,
            active_field: None,
            fields: vec![lc_id, lc_cb],
        },
        PROPS_ROW,
        O,
    );
    let out_el = lcb.op(
        lce,
        OpKind::Call {
            callee: RCallee::Direct {
                item: cached_id,
                link_name: s_action_cached,
            },
            args: vec![lc_arr, props],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        JS_VAL,
        O,
    );
    lcb.terminate(lce, RTerm::Return(Some(out_el)));
    let list_clos_fn = lcb
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("list_clos verifies");

    // 4. Negative helper `effect_child(props: PropsRow) -> JsValue` passing `props.on_bump`
    //    into `useEffect([props.on_bump.0])`.
    let eff_child_id = mk_id(503);
    let mut ecb = FuncBuilder::new(
        eff_child_id,
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![PROPS_ROW],
            result: JS_VAL,
        },
    );
    let ece = FuncBuilder::ENTRY;
    let ec_props = ecb.param(PROPS_ROW, O);
    let ec_cb = ecb.op(
        ece,
        OpKind::Field {
            base: ec_props,
            variant: None,
            field: 1,
        },
        CB_WRAP,
        O,
    );
    let ec_raw = ecb.op(
        ece,
        OpKind::Field {
            base: ec_cb,
            variant: None,
            field: 0,
        },
        JS_VAL,
        O,
    );
    let deps = ecb.op(ece, marker(s_arrlit, vec![ec_raw], 530), JS_VAL, O);
    ecb.effect(
        ece,
        OpKind::Call {
            callee: RCallee::Direct {
                item: mk_id(531),
                link_name: s_dummy,
            },
            args: vec![deps],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(use_effect_bytes)),
        },
        O,
    );
    let z_null = ecb.op(ece, marker(s_null, Vec::new(), 532), JS_VAL, O);
    ecb.terminate(ece, RTerm::Return(Some(z_null)));
    let eff_child_fn = ecb
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("effect_child verifies");

    #[derive(Clone, Copy)]
    enum CompMode {
        PositiveHandlerReadsLatest,
        NegativePropsToEffect,
        NegativeSyncBoxRef,
    }

    let build_owner = |mode: CompMode, id_num: u64| -> VerifiedFunc<PreAbi> {
        let mut b = FuncBuilder::new(
            mk_id(id_num),
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL, U32],
                result: JS_VAL,
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_items = b.param(JS_VAL, O);
        let px = b.param(U32, O);
        let n4 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let arr = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(540),
                    link_name: s_dummy,
                },
                args: vec![n4],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            O,
        );
        let dirty_bb = b.block();
        let clean_bb = b.block();
        let join_bb = b.block();
        let cb_join = b.block_param(join_bb, CB_WRAP, O);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: px,
                scrut_ty: U32,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(clean_bb),
                }],
                default: BlockTarget::bare(dirty_bb),
            },
        );
        // Dirty: wrap `BoxNew` in non-transparent `Callback(handle, ())` and store `.0` in `$[1]`.
        let clos = b.op(
            dirty_bb,
            OpKind::Aggregate {
                ty: CB_CLOSURE,
                variant: 0,
                active_field: None,
                fields: vec![px],
            },
            CB_CLOSURE,
            O,
        );
        let box_h = b.op(dirty_bb, marker(s_boxnew, vec![clos], 541), JS_VAL, O);
        let unit_v = b.op(dirty_bb, OpKind::Const(ConstTree::Unit), UNIT, O);
        let cb_new = b.op(
            dirty_bb,
            OpKind::Aggregate {
                ty: CB_WRAP,
                variant: 0,
                active_field: None,
                fields: vec![box_h, unit_v],
            },
            CB_WRAP,
            O,
        );
        let cb_new_raw = b.op(
            dirty_bb,
            OpKind::Field {
                base: cb_new,
                variant: None,
                field: 0,
            },
            JS_VAL,
            O,
        );
        let s1_d = b.op(
            dirty_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.effect(
            dirty_bb,
            marker(s_slotset, vec![arr, s1_d, cb_new_raw], 542),
            O,
        );
        b.terminate(
            dirty_bb,
            RTerm::Goto(BlockTarget {
                block: join_bb,
                args: vec![cb_new],
            }),
        );
        // Clean: read `$[1]`, wrap in `Callback`.
        let s1_c = b.op(
            clean_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let cb_old_raw = b.op(clean_bb, marker(s_slotget, vec![arr, s1_c], 543), JS_VAL, O);
        let unit_c = b.op(clean_bb, OpKind::Const(ConstTree::Unit), UNIT, O);
        let cb_old = b.op(
            clean_bb,
            OpKind::Aggregate {
                ty: CB_WRAP,
                variant: 0,
                active_field: None,
                fields: vec![cb_old_raw, unit_c],
            },
            CB_WRAP,
            O,
        );
        b.terminate(
            clean_bb,
            RTerm::Goto(BlockTarget {
                block: join_bb,
                args: vec![cb_old],
            }),
        );

        // Join: store dep copy into `$[2]` and compare `$[2] === cb.0` (just like `rows` dep!).
        let s2 = b.op(
            join_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let cb_dep_raw = b.op(
            join_bb,
            OpKind::Field {
                base: cb_join,
                variant: None,
                field: 0,
            },
            JS_VAL,
            O,
        );
        let prev_dep = b.op(join_bb, marker(s_slotget, vec![arr, s2], 544), JS_VAL, O);
        let _dep_eq = b.op(
            join_bb,
            marker(s_stricteq, vec![prev_dep, cb_dep_raw], 545),
            BOOL,
            O,
        );
        b.effect(
            join_bb,
            marker(s_slotset, vec![arr, s2, cb_dep_raw], 546),
            O,
        );

        match mode {
            CompMode::PositiveHandlerReadsLatest => {
                // Build KeyedCache `{ g: 0, a: [], ag: [], dc: 0, m: null }` in `$[3]`.
                let s3 = b.op(
                    join_bb,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 3,
                        width: IntWidth::W32,
                    }),
                    U32,
                    O,
                );
                let kg = b.op(join_bb, OpKind::Const(ConstTree::Str(s_k_g)), REF_STR, O);
                let ka = b.op(join_bb, OpKind::Const(ConstTree::Str(s_k_a)), REF_STR, O);
                let kag = b.op(join_bb, OpKind::Const(ConstTree::Str(s_k_ag)), REF_STR, O);
                let kdc = b.op(join_bb, OpKind::Const(ConstTree::Str(s_k_dc)), REF_STR, O);
                let km = b.op(join_bb, OpKind::Const(ConstTree::Str(s_k_m)), REF_STR, O);
                let z0 = b.op(
                    join_bb,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                    U32,
                    O,
                );
                let a0 = b.op(join_bb, marker(s_arrlit, Vec::new(), 547), JS_VAL, O);
                let ag0 = b.op(join_bb, marker(s_arrlit, Vec::new(), 548), JS_VAL, O);
                let m0 = b.op(join_bb, marker(s_null, Vec::new(), 549), JS_VAL, O);
                let kc = b.op(
                    join_bb,
                    marker(
                        s_objlit,
                        vec![kg, z0, ka, a0, kag, ag0, kdc, z0, km, m0],
                        550,
                    ),
                    JS_VAL,
                    O,
                );
                b.effect(join_bb, marker(s_slotset, vec![arr, s3, kc], 551), O);
                let kc_got = b.op(join_bb, marker(s_slotget, vec![arr, s3], 552), JS_VAL, O);
                let ka2 = b.op(join_bb, OpKind::Const(ConstTree::Str(s_k_a)), REF_STR, O);
                let kc_arr = b.op(
                    join_bb,
                    marker(s_propget, vec![kc_got, ka2], 553),
                    JS_VAL,
                    O,
                );
                let lclos = b.op(
                    join_bb,
                    OpKind::Aggregate {
                        ty: LIST_CLOS,
                        variant: 0,
                        active_field: None,
                        fields: vec![kc_arr, cb_join],
                    },
                    LIST_CLOS,
                    O,
                );
                let out = b.op(
                    join_bb,
                    marker(s_boxref, vec![p_items, lclos], 554),
                    JS_VAL,
                    O,
                );
                b.terminate(join_bb, RTerm::Return(Some(out)));
            }
            CompMode::NegativePropsToEffect => {
                let props = b.op(
                    join_bb,
                    OpKind::Aggregate {
                        ty: PROPS_ROW,
                        variant: 0,
                        active_field: None,
                        fields: vec![px, cb_join],
                    },
                    PROPS_ROW,
                    O,
                );
                let out = b.op(
                    join_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: eff_child_id,
                            link_name: s_effect_child,
                        },
                        args: vec![props],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    JS_VAL,
                    O,
                );
                b.terminate(join_bb, RTerm::Return(Some(out)));
            }
            CompMode::NegativeSyncBoxRef => {
                let sclos = b.op(join_bb, OpKind::Const(ConstTree::Unit), SYNC_CLOS, O);
                let out = b.op(
                    join_bb,
                    marker(s_boxref, vec![cb_dep_raw, sclos], 555),
                    JS_VAL,
                    O,
                );
                b.terminate(join_bb, RTerm::Return(Some(out)));
            }
        }
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("owner verifies")
    };

    let ok_owner = build_owner(CompMode::PositiveHandlerReadsLatest, 560);
    let bad_effect_owner = build_owner(CompMode::NegativePropsToEffect, 561);
    let bad_sync_owner = build_owner(CompMode::NegativeSyncBoxRef, 562);

    let mut items_idx = ItemIndex::new();
    items_idx.insert(
        list_clos_id,
        ItemEntry {
            name: "list_clos".to_owned(),
            params: Some(2),
            result: Some(JS_VAL),
            arguments: vec![LIST_CLOS, U32],
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );

    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("action_row"),
        mk_item("action_row", action_row_id, &interns, &[]),
    );
    table.insert(
        JsName::from("action_row_keyed_cached"),
        mk_item(
            "action_row_keyed_cached",
            cached_id,
            &interns,
            &["action_row"],
        ),
    );
    table.insert(
        JsName::from("list_clos"),
        mk_item(
            "list_clos",
            list_clos_id,
            &interns,
            &["action_row_keyed_cached"],
        ),
    );
    table.insert(
        JsName::from("effect_child"),
        mk_item("effect_child", eff_child_id, &interns, &[]),
    );
    table.insert(
        JsName::from("handler_latest"),
        mk_item("handler_latest", mk_id(560), &interns, &["list_clos"]),
    );
    table.insert(
        JsName::from("props_effect_comp"),
        mk_item("props_effect_comp", mk_id(561), &interns, &["effect_child"]),
    );
    table.insert(
        JsName::from("sync_boxref_comp"),
        mk_item("sync_boxref_comp", mk_id(562), &interns, &[]),
    );

    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::from("action_row"), Ok(action_row_fn));
    funcs.insert(
        JsName::from("action_row_keyed_cached"),
        Ok(action_cached_fn),
    );
    funcs.insert(JsName::from("list_clos"), Ok(list_clos_fn));
    funcs.insert(JsName::from("effect_child"), Ok(eff_child_fn));
    funcs.insert(JsName::from("handler_latest"), Ok(ok_owner));
    funcs.insert(JsName::from("props_effect_comp"), Ok(bad_effect_owner));
    funcs.insert(JsName::from("sync_boxref_comp"), Ok(bad_sync_owner));
    let live: BTreeSet<JsName> = table.keys().cloned().collect();

    let touched = run(
        &mut table,
        &mut funcs,
        &live,
        &items_idx,
        &HeapPlan::default(),
    )
    .touched;
    assert!(
        touched.contains(&JsName::from("handler_latest")),
        "Callback flowing through Props + BoxRef + KeyedCache + direct React element must stabilize"
    );
    assert!(
        !touched.contains(&JsName::from("props_effect_comp")),
        "Callback flowing through Props struct into useEffect MUST NOT stabilize"
    );
    assert!(
        !touched.contains(&JsName::from("sync_boxref_comp")),
        "Callback synchronously invoked via BoxRef during render MUST NOT stabilize"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "multi-function JIR-R test fixture covering shared KeyedCache helpers, detached inner MemoCache, and BoxNew wrapper"
)]
fn stabilizes_callback_through_shared_keyed_cache_helpers_inner_memo_and_box_wrapper() {
    let mut interns = Interns::default();
    let plain_js = |id: TypeId, int: Option<IntFacts>| JsFacts {
        shape: int.map_or(JsShape::Plain, JsShape::Int),
        ..JsFacts::plain(id)
    };
    const UNIT: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const U32: TypeId = TypeId(3);
    const JS_VAL: TypeId = TypeId(4);
    const CB_CLOSURE: TypeId = TypeId(5);
    const ACTION_EV_CLOS: TypeId = TypeId(6);
    const REF_STR: TypeId = TypeId(7);

    let s_jsval = interns.intern_str("JsValue");
    let s_dummy = interns.intern_str("dummy");
    let s_boxnew = interns.intern_str("mires.host.boxnew");
    let s_slotget = interns.intern_str("mires.host.slotget");
    let s_slotset = interns.intern_str("mires.host.slotset");
    let s_stricteq = interns.intern_str("mires.host.stricteq");
    let s_propget = interns.intern_str("mires.host.propget");
    let s_objlit = interns.intern_str("mires.host.objlit");
    let s_arrlit = interns.intern_str("mires.host.arrlit");
    let s_null = interns.intern_str("mires.host.null");
    let s_cb1 = interns.intern_str("mires.host.callback1");
    let s_k_g = interns.intern_str("g");
    let s_k_a = interns.intern_str("a");
    let s_k_typeof = interns.intern_str("$$typeof");
    let s_k_type = interns.intern_str("type");
    let s_k_key = interns.intern_str("key");
    let s_k_ref = interns.intern_str("ref");
    let s_k_props = interns.intern_str("props");
    let s_k_onclick = interns.intern_str("onClick");

    let s_new_detached = interns.intern_str("kc_new_detached");
    let s_get_prev = interns.intern_str("kc_get_prev");
    let s_put_next = interns.intern_str("kc_put_next");
    let s_into_ev = interns.intern_str("into_event_handler");
    let s_action_cached = interns.intern_str("action_row_cached");
    let s_action_keyed = interns.intern_str("action_row_keyed_cached");
    let s_box_wrap = interns.intern_str("host_box_new_wrap");

    let c_desc = Descriptor {
        op: JsOp::Call {
            root: BindingRoot::Module(ModuleSpecifier::new("react/compiler-runtime").unwrap()),
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: "c".to_owned(),
        slots: BTreeMap::new(),
    }
    .encode();
    let c_bytes = interns.intern_bytes(
        c_desc
            .strip_prefix(mires_marker_abi::descriptor::PREFIX)
            .unwrap()
            .as_bytes(),
    );
    let eff_desc = Descriptor {
        op: JsOp::Call {
            root: BindingRoot::Module(ModuleSpecifier::new("react").unwrap()),
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: "useEffect".to_owned(),
        slots: BTreeMap::new(),
    }
    .encode();
    let eff_bytes = interns.intern_bytes(
        eff_desc
            .strip_prefix(mires_marker_abi::descriptor::PREFIX)
            .unwrap()
            .as_bytes(),
    );
    let arr_new_desc = Descriptor {
        op: JsOp::New {
            root: BindingRoot::Global,
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: "Array".to_owned(),
        slots: BTreeMap::new(),
    }
    .encode();
    let arr_new_bytes = interns.intern_bytes(
        arr_new_desc
            .strip_prefix(mires_marker_abi::descriptor::PREFIX)
            .unwrap()
            .as_bytes(),
    );
    let arr_fill_desc = Descriptor {
        op: JsOp::Method {
            root: MemberRoot::Argument,
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: "fill".to_owned(),
        slots: BTreeMap::new(),
    }
    .encode();
    let arr_fill_bytes = interns.intern_bytes(
        arr_fill_desc
            .strip_prefix(mires_marker_abi::descriptor::PREFIX)
            .unwrap()
            .as_bytes(),
    );

    let def_of = |h: u64| DefinitionId {
        crate_id: 0,
        local_hash: h,
    };
    let mk_id = |h: u64| ItemId {
        definition: def_of(h),
        instantiation: 0,
    };

    interns.intern_type(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::MIN),
        js: plain_js(UNIT, None),
    });
    interns.intern_type(TypeDescriptor {
        id: BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: plain_js(BOOL, None),
    });
    interns.intern_type(TypeDescriptor {
        id: U32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(
            U32,
            Some(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
        ),
    });
    interns.intern_type(TypeDescriptor {
        id: JS_VAL,
        name: None,
        kind: TypeKind::Adt {
            def: def_of(600),
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_jsval,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: U32,
            }),
            peeled: U32,
            ..plain_js(U32, None)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: CB_CLOSURE,
        name: None,
        kind: TypeKind::Closure {
            def: def_of(601),
            upvars: vec![U32],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(CB_CLOSURE, None),
    });
    interns.intern_type(TypeDescriptor {
        id: ACTION_EV_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: def_of(602),
            upvars: vec![U32, JS_VAL],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(ACTION_EV_CLOS, None),
    });
    interns.intern_type(TypeDescriptor {
        id: REF_STR,
        name: None,
        kind: TypeKind::Reference {
            mutable: false,
            pointee: U32,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(REF_STR, None),
    });

    let marker = |sec: StrId, args: Vec<ValueId>, h: u64| OpKind::Call {
        callee: RCallee::Direct {
            item: mk_id(h),
            link_name: s_dummy,
        },
        args,
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Host(HostPayload::Marker {
            section: sec,
            def: def_of(h),
            helpers: Vec::new(),
        }),
    };
    const O: OriginId = OriginId(0);

    let new_detached_id = mk_id(610);
    let get_prev_id = mk_id(611);
    let put_next_id = mk_id(612);
    let into_ev_id = mk_id(613);
    let action_cached_id = mk_id(614);
    let action_keyed_id = mk_id(615);
    let box_wrap_id = mk_id(616);

    // 1. `kc_new_detached() -> JsValue`: 0-arg helper returning `{ g: 0, a: [] }`.
    let new_detached_fn = {
        let mut b = FuncBuilder::new(
            new_detached_id,
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: JS_VAL,
            },
        );
        let e = FuncBuilder::ENTRY;
        let kg = b.op(e, OpKind::Const(ConstTree::Str(s_k_g)), REF_STR, O);
        let ka = b.op(e, OpKind::Const(ConstTree::Str(s_k_a)), REF_STR, O);
        let z0 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let a0 = b.op(e, marker(s_arrlit, Vec::new(), 620), JS_VAL, O);
        let obj = b.op(e, marker(s_objlit, vec![kg, z0, ka, a0], 621), JS_VAL, O);
        b.terminate(e, RTerm::Return(Some(obj)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("new_detached verifies")
    };

    // 2. Shared `kc_get_prev(arr, key) -> JsValue` returning `SlotGet(arr, key)`.
    let get_prev_fn = {
        let mut b = FuncBuilder::new(
            get_prev_id,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL, U32],
                result: JS_VAL,
            },
        );
        let e = FuncBuilder::ENTRY;
        let arr = b.param(JS_VAL, O);
        let key = b.param(U32, O);
        let got = b.op(e, marker(s_slotget, vec![arr, key], 622), JS_VAL, O);
        b.terminate(e, RTerm::Return(Some(got)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("get_prev verifies")
    };

    // 3. Shared `kc_put_next(arr, key, entry) -> ()` executing `SlotSet(arr, key, entry)`.
    let put_next_fn = {
        let mut b = FuncBuilder::new(
            put_next_id,
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL, U32, JS_VAL],
                result: UNIT,
            },
        );
        let e = FuncBuilder::ENTRY;
        let arr = b.param(JS_VAL, O);
        let key = b.param(U32, O);
        let entry = b.param(JS_VAL, O);
        b.effect(e, marker(s_slotset, vec![arr, key, entry], 623), O);
        b.terminate(e, RTerm::Return(None));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("put_next verifies")
    };

    // 4. Uninlined `into_event_handler(clos) -> JsValue` calling `Callback1(clos)` and returning it.
    let into_ev_fn = {
        let mut b = FuncBuilder::new(
            into_ev_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![ACTION_EV_CLOS],
                result: JS_VAL,
            },
        );
        let e = FuncBuilder::ENTRY;
        let clos = b.param(ACTION_EV_CLOS, O);
        let jsfn = b.op(e, marker(s_cb1, vec![clos], 624), JS_VAL, O);
        b.terminate(e, RTerm::Return(Some(jsfn)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("into_ev verifies")
    };

    // 5. `action_row_cached(id, cb, inner_c) -> JsValue`:
    //    caches `cb` in `inner_c[0]` (dep check via StrictEq) and `jsfn` from `into_ev` in
    //    `inner_c[1]`, then builds React 19 direct element `ObjLit`.
    let action_cached_fn = {
        let mut b = FuncBuilder::new(
            action_cached_id,
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
                arguments: vec![U32, JS_VAL, JS_VAL],
                result: JS_VAL,
            },
        );
        let e = FuncBuilder::ENTRY;
        let id = b.param(U32, O);
        let cb = b.param(JS_VAL, O);
        let inner_c = b.param(JS_VAL, O);
        let c0 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c1 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let prev_dep = b.op(e, marker(s_slotget, vec![inner_c, c0], 625), JS_VAL, O);
        let _eq = b.op(e, marker(s_stricteq, vec![prev_dep, cb], 626), BOOL, O);
        b.effect(e, marker(s_slotset, vec![inner_c, c0, cb], 627), O);
        let ev_clos = b.op(
            e,
            OpKind::Aggregate {
                ty: ACTION_EV_CLOS,
                variant: 0,
                active_field: None,
                fields: vec![id, cb],
            },
            ACTION_EV_CLOS,
            O,
        );
        let jsfn = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: into_ev_id,
                    link_name: s_into_ev,
                },
                args: vec![ev_clos],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        b.effect(e, marker(s_slotset, vec![inner_c, c1, jsfn], 628), O);
        let jsfn_cached = b.op(e, marker(s_slotget, vec![inner_c, c1], 629), JS_VAL, O);
        let k_onclick = b.op(e, OpKind::Const(ConstTree::Str(s_k_onclick)), REF_STR, O);
        let btn_props = b.op(
            e,
            marker(s_objlit, vec![k_onclick, jsfn_cached], 630),
            JS_VAL,
            O,
        );
        let k_typeof = b.op(e, OpKind::Const(ConstTree::Str(s_k_typeof)), REF_STR, O);
        let k_type = b.op(e, OpKind::Const(ConstTree::Str(s_k_type)), REF_STR, O);
        let k_key = b.op(e, OpKind::Const(ConstTree::Str(s_k_key)), REF_STR, O);
        let k_ref = b.op(e, OpKind::Const(ConstTree::Str(s_k_ref)), REF_STR, O);
        let k_props = b.op(e, OpKind::Const(ConstTree::Str(s_k_props)), REF_STR, O);
        let v_null = b.op(e, marker(s_null, Vec::new(), 631), JS_VAL, O);
        let el = b.op(
            e,
            marker(
                s_objlit,
                vec![
                    k_typeof, v_null, k_type, v_null, k_key, v_null, k_ref, v_null, k_props,
                    btn_props,
                ],
                632,
            ),
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(el)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("action_cached verifies")
    };

    // 6. `action_row_keyed_cached(kc_arr, id, cb) -> JsValue`:
    //    calls `kc_get_prev(kc_arr, id)`, checks `prev[2] === cb`, gets/allocates `inner_c`
    //    (`prev[1][0]` or `new Array(2).fill(null)`), calls `action_row_cached(id, cb, inner_c)`,
    //    and stores `[el, [inner_c], cb]` via `kc_put_next(kc_arr, id, entry)`.
    let action_keyed_fn = {
        let mut b = FuncBuilder::new(
            action_keyed_id,
            Signature {
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL, U32, JS_VAL],
                result: JS_VAL,
            },
        );
        let e = FuncBuilder::ENTRY;
        let kc_arr = b.param(JS_VAL, O);
        let id = b.param(U32, O);
        let cb = b.param(JS_VAL, O);
        let prev = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: get_prev_id,
                    link_name: s_get_prev,
                },
                args: vec![kc_arr, id],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let c2 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let prev_cb = b.op(e, marker(s_slotget, vec![prev, c2], 633), JS_VAL, O);
        let _eq = b.op(e, marker(s_stricteq, vec![prev_cb, cb], 634), BOOL, O);
        let reuse_bb = b.block();
        let fresh_bb = b.block();
        let render_bb = b.block();
        let inner_c = b.block_param(render_bb, JS_VAL, O);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: id,
                scrut_ty: U32,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(reuse_bb),
                }],
                default: BlockTarget::bare(fresh_bb),
            },
        );
        let c1_r = b.op(
            reuse_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c0_r = b.op(
            reuse_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let prev_subs = b.op(
            reuse_bb,
            marker(s_slotget, vec![prev, c1_r], 635),
            JS_VAL,
            O,
        );
        let old_inner = b.op(
            reuse_bb,
            marker(s_slotget, vec![prev_subs, c0_r], 636),
            JS_VAL,
            O,
        );
        b.terminate(
            reuse_bb,
            RTerm::Goto(BlockTarget {
                block: render_bb,
                args: vec![old_inner],
            }),
        );
        let n2 = b.op(
            fresh_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let raw_arr = b.op(
            fresh_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(637),
                    link_name: s_dummy,
                },
                args: vec![n2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(arr_new_bytes)),
            },
            JS_VAL,
            O,
        );
        let sent = b.op(fresh_bb, marker(s_null, Vec::new(), 638), JS_VAL, O);
        let filled = b.op(
            fresh_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(639),
                    link_name: s_dummy,
                },
                args: vec![raw_arr, sent],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(arr_fill_bytes)),
            },
            JS_VAL,
            O,
        );
        b.terminate(
            fresh_bb,
            RTerm::Goto(BlockTarget {
                block: render_bb,
                args: vec![filled],
            }),
        );
        let el = b.op(
            render_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: action_cached_id,
                    link_name: s_action_cached,
                },
                args: vec![id, cb, inner_c],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let subs = b.op(render_bb, marker(s_arrlit, vec![inner_c], 640), JS_VAL, O);
        let entry = b.op(
            render_bb,
            marker(s_arrlit, vec![el, subs, cb], 641),
            JS_VAL,
            O,
        );
        b.effect(
            render_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: put_next_id,
                    link_name: s_put_next,
                },
                args: vec![kc_arr, id, entry],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        b.terminate(render_bb, RTerm::Return(Some(el)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("action_keyed verifies")
    };

    // 7. Uninlined 1-op `host_box_new_wrap(clos) -> JsValue`.
    let box_wrap_fn = {
        let mut b = FuncBuilder::new(
            box_wrap_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![CB_CLOSURE],
                result: JS_VAL,
            },
        );
        let e = FuncBuilder::ENTRY;
        let p = b.param(CB_CLOSURE, O);
        let res = b.op(e, marker(s_boxnew, vec![p], 642), JS_VAL, O);
        b.terminate(e, RTerm::Return(Some(res)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("box_wrap verifies")
    };

    // 8. Unrelated component calling the SAME shared `kc_get_prev` and passing the result into
    //    `useEffect`: proves context-sensitive return routing isolates `handler_latest`!
    let unrelated_id = mk_id(650);
    let unrelated_fn = {
        let mut b = FuncBuilder::new(
            unrelated_id,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL, U32],
                result: UNIT,
            },
        );
        let e = FuncBuilder::ENTRY;
        let arr = b.param(JS_VAL, O);
        let k = b.param(U32, O);
        let prev = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: get_prev_id,
                    link_name: s_get_prev,
                },
                args: vec![arr, k],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(651),
                    link_name: s_dummy,
                },
                args: vec![prev],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(eff_bytes)),
            },
            O,
        );
        b.terminate(e, RTerm::Return(None));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("unrelated verifies")
    };

    // 9. `handler_latest(x)`: uses `host_box_new_wrap`, `kc_new_detached`, `action_row_keyed_cached`.
    let owner_id = mk_id(660);
    let owner_fn = {
        let mut b = FuncBuilder::new(
            owner_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![U32],
                result: JS_VAL,
            },
        );
        let e = FuncBuilder::ENTRY;
        let px = b.param(U32, O);
        let n4 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let arr = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(661),
                    link_name: s_dummy,
                },
                args: vec![n4],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            O,
        );
        let dirty_bb = b.block();
        let clean_bb = b.block();
        let join_bb = b.block();
        let cb_join = b.block_param(join_bb, JS_VAL, O);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: px,
                scrut_ty: U32,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(clean_bb),
                }],
                default: BlockTarget::bare(dirty_bb),
            },
        );
        let clos = b.op(
            dirty_bb,
            OpKind::Aggregate {
                ty: CB_CLOSURE,
                variant: 0,
                active_field: None,
                fields: vec![px],
            },
            CB_CLOSURE,
            O,
        );
        let box_h = b.op(
            dirty_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: box_wrap_id,
                    link_name: s_box_wrap,
                },
                args: vec![clos],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let s1_d = b.op(
            dirty_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.effect(dirty_bb, marker(s_slotset, vec![arr, s1_d, box_h], 662), O);
        b.terminate(
            dirty_bb,
            RTerm::Goto(BlockTarget {
                block: join_bb,
                args: vec![box_h],
            }),
        );
        let s1_c = b.op(
            clean_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let old_h = b.op(clean_bb, marker(s_slotget, vec![arr, s1_c], 663), JS_VAL, O);
        b.terminate(
            clean_bb,
            RTerm::Goto(BlockTarget {
                block: join_bb,
                args: vec![old_h],
            }),
        );
        let s2 = b.op(
            join_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let kc = b.op(
            join_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: new_detached_id,
                    link_name: s_new_detached,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        b.effect(join_bb, marker(s_slotset, vec![arr, s2, kc], 664), O);
        let kc_got = b.op(join_bb, marker(s_slotget, vec![arr, s2], 665), JS_VAL, O);
        let ka = b.op(join_bb, OpKind::Const(ConstTree::Str(s_k_a)), REF_STR, O);
        let kc_arr = b.op(join_bb, marker(s_propget, vec![kc_got, ka], 666), JS_VAL, O);
        let out = b.op(
            join_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: action_keyed_id,
                    link_name: s_action_keyed,
                },
                args: vec![kc_arr, px, cb_join],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        b.terminate(join_bb, RTerm::Return(Some(out)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("owner verifies")
    };

    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("kc_new_detached"),
        mk_item("kc_new_detached", new_detached_id, &interns, &[]),
    );
    table.insert(
        JsName::from("kc_get_prev"),
        mk_item("kc_get_prev", get_prev_id, &interns, &[]),
    );
    table.insert(
        JsName::from("kc_put_next"),
        mk_item("kc_put_next", put_next_id, &interns, &[]),
    );
    table.insert(
        JsName::from("into_event_handler"),
        mk_item("into_event_handler", into_ev_id, &interns, &[]),
    );
    table.insert(
        JsName::from("action_row_cached"),
        mk_item(
            "action_row_cached",
            action_cached_id,
            &interns,
            &["into_event_handler"],
        ),
    );
    table.insert(
        JsName::from("action_row_keyed_cached"),
        mk_item(
            "action_row_keyed_cached",
            action_keyed_id,
            &interns,
            &["kc_get_prev", "kc_put_next", "action_row_cached"],
        ),
    );
    table.insert(
        JsName::from("host_box_new_wrap"),
        mk_item("host_box_new_wrap", box_wrap_id, &interns, &[]),
    );
    table.insert(
        JsName::from("unrelated_comp"),
        mk_item("unrelated_comp", unrelated_id, &interns, &["kc_get_prev"]),
    );
    table.insert(
        JsName::from("handler_latest"),
        mk_item(
            "handler_latest",
            owner_id,
            &interns,
            &[
                "host_box_new_wrap",
                "kc_new_detached",
                "action_row_keyed_cached",
            ],
        ),
    );

    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::from("kc_new_detached"), Ok(new_detached_fn));
    funcs.insert(JsName::from("kc_get_prev"), Ok(get_prev_fn));
    funcs.insert(JsName::from("kc_put_next"), Ok(put_next_fn));
    funcs.insert(JsName::from("into_event_handler"), Ok(into_ev_fn));
    funcs.insert(JsName::from("action_row_cached"), Ok(action_cached_fn));
    funcs.insert(JsName::from("action_row_keyed_cached"), Ok(action_keyed_fn));
    funcs.insert(JsName::from("host_box_new_wrap"), Ok(box_wrap_fn));
    funcs.insert(JsName::from("unrelated_comp"), Ok(unrelated_fn));
    funcs.insert(JsName::from("handler_latest"), Ok(owner_fn));
    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let items_idx = ItemIndex::new();

    let touched = run(
        &mut table,
        &mut funcs,
        &live,
        &items_idx,
        &HeapPlan::default(),
    )
    .touched;
    assert!(
        touched.contains(&JsName::from("handler_latest")),
        "Callback through shared KeyedCache helpers + inner detached MemoCache + uninlined IntoEventHandler + HostBox::new wrapper must stabilize"
    );
    let updated = funcs
        .get(&JsName::from("handler_latest"))
        .unwrap()
        .as_ref()
        .unwrap();
    let upd_interns = table
        .get(&JsName::from("handler_latest"))
        .unwrap()
        .jir
        .interns()
        .unwrap();
    let has_2arg_boxnew = updated.blocks.iter().any(|blk| {
        blk.plain_ops.iter().any(|op| {
            call_host_intrinsic(op, upd_interns) == Some(HostIntrinsic::BoxNew)
                && matches!(&op.kind, OpKind::Call { args, .. } if args.len() == 2)
        })
    });
    assert!(
        has_2arg_boxnew,
        "host_box_new_wrap call must be rewritten into 2-arg BoxNew([payload, prev])"
    );
}

fn native_heap_plan() -> HeapPlan {
    HeapPlan::test_unregistered()
}

fn zc_marker(section: StrId, link_name: StrId, args: Vec<ValueId>, salt: u64) -> OpKind {
    let def = DefinitionId {
        crate_id: 9,
        local_hash: salt,
    };
    OpKind::Call {
        callee: RCallee::Direct {
            item: ItemId {
                definition: def,
                instantiation: 0,
            },
            link_name,
        },
        args,
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Host(HostPayload::Marker {
            section,
            def,
            helpers: Vec::new(),
        }),
    }
}

fn func_has_intrinsic(func: &Func, interns: &Interns, target: HostIntrinsic) -> bool {
    func.blocks.iter().any(|b| {
        b.all_ops()
            .any(|op| call_host_intrinsic(op, interns) == Some(target))
    })
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers Case A standalone eval_slot + decode_cached positive tests and mutated/owned-param/boxmut/heap negative tests"
)]
fn elides_standalone_eval_slot_and_decode_cached_and_rejects_mutated_or_aliasing_slots() {
    use mires_object::jir::types::DropKind;

    let mut interns = base_interns();
    let plain_js = |id: TypeId, is_indirect: bool, needs_clone: bool| JsFacts {
        is_indirect,
        needs_clone,
        ..JsFacts::plain(id)
    };

    let str_ty = TypeId(200);
    let bin_ty = TypeId(201);
    let vec_bin_ty = TypeId(202);
    let ref_vec_bin_ty = TypeId(203);
    let mut_ref_vec_bin_ty = TypeId(204);
    let raw_const_bin_ty = TypeId(205);
    let raw_mut_bin_ty = TypeId(206);
    let clone_clos_ty = TypeId(207);

    let s_label = interns.intern_str("label");
    let s_count = interns.intern_str("count");
    let s_len = interns.intern_str("len");
    let s_bin = interns.intern_str("Bin");
    let s_vec = interns.intern_str("Vec");
    let s_str = interns.intern_str("String");
    let s_copy_no = interns.intern_str("copy_nonoverlapping");

    let mut str_desc = TypeDescriptor {
        id: str_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 200,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_str,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(str_ty, true, true),
    };
    str_desc.layout.drop = DropKind::Structural;
    interns.intern_type(str_desc);

    let mut bin_desc = TypeDescriptor {
        id: bin_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 201,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_bin,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_label),
                        ty: str_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_count),
                        ty: U32,
                        offset: 12,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(bin_ty, true, true),
    };
    bin_desc.layout.drop = DropKind::Structural;
    interns.intern_type(bin_desc);

    let mut vec_desc = TypeDescriptor {
        id: vec_bin_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 202,
            },
            args: vec![bin_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_len),
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(vec_bin_ty, true, true),
    };
    vec_desc.layout.drop = DropKind::Own;
    interns.intern_type(vec_desc);

    for (id, mutable) in [(ref_vec_bin_ty, false), (mut_ref_vec_bin_ty, true)] {
        let mut d = TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: vec_bin_ty,
                mutable,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(id, false, false),
        };
        d.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(d);
    }
    for (id, mutable) in [(raw_const_bin_ty, false), (raw_mut_bin_ty, true)] {
        let mut d = TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: bin_ty,
                mutable,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(id, false, false),
        };
        d.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(d);
    }

    let clone_clos_def = DefinitionId {
        crate_id: 1,
        local_hash: 207,
    };
    interns.intern_type(TypeDescriptor {
        id: clone_clos_ty,
        name: None,
        kind: TypeKind::Closure {
            def: clone_clos_def,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::zst(),
        js: plain_js(clone_clos_ty, false, false),
    });

    let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
    let s_slotget = interns.intern_str("mires.host.slotget");
    let s_slotset = interns.intern_str("mires.host.slotset");
    let s_stricteq = interns.intern_str("mires.host.stricteq");
    let s_boxnew = interns.intern_str("mires.host.boxnew");
    let s_boxref = interns.intern_str("mires.host.boxref");
    let s_boxmut = interns.intern_str("mires.host.boxmut");
    let s_dummy = interns.intern_str("dummy");
    let s_vec_clone = interns.intern_str("vec_bin_clone");
    let s_get_cloned = interns.intern_str("hb_get_cloned");
    let s_make_vec = interns.intern_str("make_vec_bin");
    let s_eval_slot = interns.intern_str("eval_slot_vec_bin");
    let s_decode_cached = interns.intern_str("decode_cached_vec_bin");
    let s_mut_owned = interns.intern_str("mutates_owned_vec");

    let vec_clone_id = mk_id(300);
    let clone_clos_id = ItemId {
        definition: clone_clos_def,
        instantiation: clone_clos_ty.0,
    };
    let get_cloned_id = mk_id(301);
    let make_vec_id = mk_id(302);
    let eval_slot_id = mk_id(303);
    let decode_cached_id = mk_id(304);
    let mut_owned_id = mk_id(305);
    let comp_id = mk_id(306);

    // Pure `vec_bin_clone(&Vec<Bin>) -> Vec<Bin>`: allocates via NativeVecWithCapacity.
    let vec_clone_fn = {
        let mut b = FuncBuilder::new(
            vec_clone_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![ref_vec_bin_ty],
                result: vec_bin_ty,
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_ref = b.param(ref_vec_bin_ty, O);
        let n = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(310),
                    link_name: s_dummy,
                },
                args: vec![p_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(311),
                    link_name: s_dummy,
                },
                args: vec![n],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
            },
            vec_bin_ty,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("vec_bin_clone verifies")
    };

    // Closure body `(env: ZST, r: &Vec<Bin>) -> Vec<Bin>` delegating to `vec_bin_clone`.
    let clone_clos_fn = {
        let mut b = FuncBuilder::new(
            clone_clos_id,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![clone_clos_ty, ref_vec_bin_ty],
                result: vec_bin_ty,
            },
        );
        let e = FuncBuilder::ENTRY;
        let _env = b.param(clone_clos_ty, O);
        let p_ref = b.param(ref_vec_bin_ty, O);
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: vec_clone_id,
                    link_name: s_vec_clone,
                },
                args: vec![p_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            vec_bin_ty,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("clone_clos verifies")
    };

    // `hb_get_cloned(raw: JsValue) -> Vec<Bin>` calling `BoxRef(raw, clone_clos)`.
    let get_cloned_fn = {
        let mut b = FuncBuilder::new(
            get_cloned_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL],
                result: vec_bin_ty,
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_box = b.param(JS_VAL, O);
        let clos = b.op(
            e,
            OpKind::Aggregate {
                ty: clone_clos_ty,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            clone_clos_ty,
            O,
        );
        let out = b.op(
            e,
            zc_marker(s_boxref, s_dummy, vec![p_box, clos], 320),
            vec_bin_ty,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("get_cloned verifies")
    };

    // Pure producer `make_vec_bin(n: u32) -> Vec<Bin>`.
    let make_vec_fn = {
        let mut b = FuncBuilder::new(
            make_vec_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![U32],
                result: vec_bin_ty,
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_n = b.param(U32, O);
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(312),
                    link_name: s_dummy,
                },
                args: vec![p_n],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
            },
            vec_bin_ty,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("make_vec verifies")
    };

    // Standalone `eval_slot_vec_bin(cache: JsValue, slot: u32, dirty: bool, n: u32) -> Vec<Bin>`.
    let build_eval_slot = || {
        let mut b = FuncBuilder::new(
            eval_slot_id,
            Signature {
                abi: AbiSignature {
                    parameters: 4,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL, U32, BOOL, U32],
                result: vec_bin_ty,
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_cache = b.param(JS_VAL, O);
        let p_slot = b.param(U32, O);
        let p_dirty = b.param(BOOL, O);
        let p_n = b.param(U32, O);
        let miss_bb = b.block();
        let hit_bb = b.block();
        let join_bb = b.block();
        let j_res = b.block_param(join_bb, vec_bin_ty, O);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: p_dirty,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(miss_bb),
                }],
                default: BlockTarget::bare(hit_bb),
            },
        );
        let val = b.op(
            miss_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: make_vec_id,
                    link_name: s_make_vec,
                },
                args: vec![p_n],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            vec_bin_ty,
            O,
        );
        let ref_val = b.op(
            miss_bb,
            OpKind::BorrowView {
                root: Root::Value(val),
                path: Vec::new(),
                mutable: false,
            },
            ref_vec_bin_ty,
            O,
        );
        let cloned = b.op(
            miss_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: vec_clone_id,
                    link_name: s_vec_clone,
                },
                args: vec![ref_val],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            vec_bin_ty,
            O,
        );
        let boxed = b.op(
            miss_bb,
            zc_marker(s_boxnew, s_dummy, vec![cloned], 330),
            JS_VAL,
            O,
        );
        b.effect(
            miss_bb,
            zc_marker(s_slotset, s_dummy, vec![p_cache, p_slot, boxed], 331),
            O,
        );
        b.terminate(miss_bb, RTerm::Goto(BlockTarget::new(join_bb, vec![val])));

        let raw = b.op(
            hit_bb,
            zc_marker(s_slotget, s_dummy, vec![p_cache, p_slot], 332),
            JS_VAL,
            O,
        );
        let loaded = b.op(
            hit_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: get_cloned_id,
                    link_name: s_get_cloned,
                },
                args: vec![raw],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            vec_bin_ty,
            O,
        );
        b.terminate(hit_bb, RTerm::Goto(BlockTarget::new(join_bb, vec![loaded])));
        b.terminate(join_bb, RTerm::Return(Some(j_res)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("eval_slot verifies")
    };

    // Standalone `decode_cached_vec_bin(cache, dep_slot, val_slot, raw_prop) -> Vec<Bin>`.
    let build_decode_cached = || {
        let mut b = FuncBuilder::new(
            decode_cached_id,
            Signature {
                abi: AbiSignature {
                    parameters: 4,
                    ..AbiSignature::default()
                },
                arguments: vec![JS_VAL, U32, U32, JS_VAL],
                result: vec_bin_ty,
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_cache = b.param(JS_VAL, O);
        let p_dep = b.param(U32, O);
        let p_val = b.param(U32, O);
        let p_raw = b.param(JS_VAL, O);
        let miss_bb = b.block();
        let hit_bb = b.block();
        let join_bb = b.block();
        let j_res = b.block_param(join_bb, vec_bin_ty, O);
        let prev_dep = b.op(
            e,
            zc_marker(s_slotget, s_dummy, vec![p_cache, p_dep], 340),
            JS_VAL,
            O,
        );
        let eq = b.op(
            e,
            zc_marker(s_stricteq, s_dummy, vec![prev_dep, p_raw], 341),
            BOOL,
            O,
        );
        b.terminate(
            e,
            RTerm::Switch {
                scrut: eq,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(hit_bb),
                }],
                default: BlockTarget::bare(miss_bb),
            },
        );
        let zero = b.op(
            miss_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let dec = b.op(
            miss_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: make_vec_id,
                    link_name: s_make_vec,
                },
                args: vec![zero],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            vec_bin_ty,
            O,
        );
        b.effect(
            miss_bb,
            zc_marker(s_slotset, s_dummy, vec![p_cache, p_dep, p_raw], 342),
            O,
        );
        let ref_dec = b.op(
            miss_bb,
            OpKind::BorrowView {
                root: Root::Value(dec),
                path: Vec::new(),
                mutable: false,
            },
            ref_vec_bin_ty,
            O,
        );
        let cloned = b.op(
            miss_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: vec_clone_id,
                    link_name: s_vec_clone,
                },
                args: vec![ref_dec],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            vec_bin_ty,
            O,
        );
        let boxed = b.op(
            miss_bb,
            zc_marker(s_boxnew, s_dummy, vec![cloned], 343),
            JS_VAL,
            O,
        );
        b.effect(
            miss_bb,
            zc_marker(s_slotset, s_dummy, vec![p_cache, p_val, boxed], 344),
            O,
        );
        b.terminate(miss_bb, RTerm::Goto(BlockTarget::new(join_bb, vec![dec])));

        let raw = b.op(
            hit_bb,
            zc_marker(s_slotget, s_dummy, vec![p_cache, p_val], 345),
            JS_VAL,
            O,
        );
        let loaded = b.op(
            hit_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: get_cloned_id,
                    link_name: s_get_cloned,
                },
                args: vec![raw],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            vec_bin_ty,
            O,
        );
        b.terminate(hit_bb, RTerm::Goto(BlockTarget::new(join_bb, vec![loaded])));
        b.terminate(join_bb, RTerm::Return(Some(j_res)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("decode_cached verifies")
    };

    // Owned-param `render_pure` mutator: `fn mutates_owned_vec(mut v: Vec<Bin>) -> u32 { v.push(...); 0 }`
    let mut_owned_fn = {
        let mut b = FuncBuilder::new(
            mut_owned_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![vec_bin_ty],
                result: U32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let pv = b.param(vec_bin_ty, O);
        let c = b.cell(vec_bin_ty, false, O);
        b.effect(e, OpKind::CellAlloc(c), O);
        b.effect(e, OpKind::CellStore { cell: c, v: pv }, O);
        let mv = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c),
                path: Vec::new(),
                mutable: true,
            },
            mut_ref_vec_bin_ty,
            O,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(350),
                    link_name: s_dummy,
                },
                args: vec![mv],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecClear),
            },
            O,
        );
        let z = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(z)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("mutates_owned verifies")
    };

    #[derive(Clone, Copy)]
    enum Mode {
        PositiveReadOnlyAndCopyNonOverlapping,
        PositiveDecodeCached,
        NegativeDirectMutate,
        NegativeOwnedParamMutate,
        NegativeAliasBoxMut,
        NegativeSameDepValSlot,
    }

    let run_case = |mode: Mode,
                    heap: &HeapPlan|
     -> (BTreeSet<JsName>, VerifiedFunc<PreAbi>, Interns) {
        let mut cb = FuncBuilder::new(
            comp_id,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![BOOL, JS_VAL],
                result: U32,
            },
        );
        let ce = FuncBuilder::ENTRY;
        let p_dirty = cb.param(BOOL, O);
        let p_prop = cb.param(JS_VAL, O);
        let n4 = cb.op(
            ce,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let cache = cb.op(
            ce,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(360),
                    link_name: s_dummy,
                },
                args: vec![n4],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            O,
        );
        let s0 = cb.op(
            ce,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let s1 = cb.op(
            ce,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );

        let vec_val = match mode {
            Mode::PositiveDecodeCached => cb.op(
                ce,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: decode_cached_id,
                        link_name: s_decode_cached,
                    },
                    args: vec![cache, s0, s1, p_prop],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                vec_bin_ty,
                O,
            ),
            Mode::NegativeSameDepValSlot => cb.op(
                ce,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: decode_cached_id,
                        link_name: s_decode_cached,
                    },
                    args: vec![cache, s1, s1, p_prop],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                vec_bin_ty,
                O,
            ),
            _ => cb.op(
                ce,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: eval_slot_id,
                        link_name: s_eval_slot,
                    },
                    args: vec![cache, s1, p_dirty, n4],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                vec_bin_ty,
                O,
            ),
        };

        let ret_u32 = match mode {
            Mode::PositiveReadOnlyAndCopyNonOverlapping | Mode::PositiveDecodeCached => {
                let r = cb.op(
                    ce,
                    OpKind::BorrowView {
                        root: Root::Value(vec_val),
                        path: Vec::new(),
                        mutable: false,
                    },
                    ref_vec_bin_ty,
                    O,
                );
                let src_ptr = cb.op(
                    ce,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_id(361),
                            link_name: s_dummy,
                        },
                        args: vec![r],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecAsPtr),
                    },
                    raw_const_bin_ty,
                    O,
                );
                let dst_vec = cb.op(
                    ce,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_id(362),
                            link_name: s_dummy,
                        },
                        args: vec![n4],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
                    },
                    vec_bin_ty,
                    O,
                );
                let dst_mut = cb.op(
                    ce,
                    OpKind::BorrowView {
                        root: Root::Value(dst_vec),
                        path: Vec::new(),
                        mutable: true,
                    },
                    mut_ref_vec_bin_ty,
                    O,
                );
                let dst_ptr = cb.op(
                    ce,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_id(363),
                            link_name: s_dummy,
                        },
                        args: vec![dst_mut],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
                    },
                    raw_mut_bin_ty,
                    O,
                );
                // Read-only `copy_nonoverlapping(src = cached, dst = fresh, count = n4)` (`to_vec`).
                cb.effect(
                    ce,
                    OpKind::Intrinsic {
                        name: s_copy_no,
                        types: vec![bin_ty],
                        fallback: None,
                        args: vec![src_ptr, dst_ptr, n4],
                        track_caller: CallerLocation::None,
                    },
                    O,
                );
                cb.op(
                    ce,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_id(364),
                            link_name: s_dummy,
                        },
                        args: vec![r],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecLen),
                    },
                    U32,
                    O,
                )
            }
            Mode::NegativeDirectMutate => {
                let mv = cb.op(
                    ce,
                    OpKind::BorrowView {
                        root: Root::Value(vec_val),
                        path: Vec::new(),
                        mutable: true,
                    },
                    mut_ref_vec_bin_ty,
                    O,
                );
                cb.effect(
                    ce,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_id(365),
                            link_name: s_dummy,
                        },
                        args: vec![mv],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecClear),
                    },
                    O,
                );
                s0
            }
            Mode::NegativeOwnedParamMutate => cb.op(
                ce,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mut_owned_id,
                        link_name: s_mut_owned,
                    },
                    args: vec![vec_val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                O,
            ),
            Mode::NegativeAliasBoxMut => {
                let leaked = cb.op(
                    ce,
                    zc_marker(s_slotget, s_dummy, vec![cache, s1], 366),
                    JS_VAL,
                    O,
                );
                let clos = cb.op(
                    ce,
                    OpKind::Aggregate {
                        ty: clone_clos_ty,
                        variant: 0,
                        active_field: None,
                        fields: Vec::new(),
                    },
                    clone_clos_ty,
                    O,
                );
                cb.effect(ce, zc_marker(s_boxmut, s_dummy, vec![leaked, clos], 367), O);
                s0
            }
            Mode::NegativeSameDepValSlot => {
                let r = cb.op(
                    ce,
                    OpKind::BorrowView {
                        root: Root::Value(vec_val),
                        path: Vec::new(),
                        mutable: false,
                    },
                    ref_vec_bin_ty,
                    O,
                );
                cb.op(
                    ce,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_id(368),
                            link_name: s_dummy,
                        },
                        args: vec![r],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecLen),
                    },
                    U32,
                    O,
                )
            }
        };
        cb.terminate(ce, RTerm::Return(Some(ret_u32)));
        let comp_fn = cb
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("comp verifies");

        let mut table = BTreeMap::new();
        let mut comp_item = mk_item(
            "comp",
            comp_id,
            &interns,
            &[
                "eval_slot_vec_bin",
                "decode_cached_vec_bin",
                "mutates_owned_vec",
            ],
        );
        comp_item.linkage = Linkage::rooted("comp".into());
        table.insert(JsName::from("comp"), comp_item);
        table.insert(
            JsName::from("vec_bin_clone"),
            mk_item("vec_bin_clone", vec_clone_id, &interns, &[]),
        );
        table.insert(
            JsName::from("clone_clos"),
            mk_item("clone_clos", clone_clos_id, &interns, &["vec_bin_clone"]),
        );
        table.insert(
            JsName::from("hb_get_cloned"),
            mk_item("hb_get_cloned", get_cloned_id, &interns, &["clone_clos"]),
        );
        table.insert(
            JsName::from("make_vec_bin"),
            mk_item("make_vec_bin", make_vec_id, &interns, &[]),
        );
        table.insert(
            JsName::from("eval_slot_vec_bin"),
            mk_item(
                "eval_slot_vec_bin",
                eval_slot_id,
                &interns,
                &["make_vec_bin", "vec_bin_clone", "hb_get_cloned"],
            ),
        );
        table.insert(
            JsName::from("decode_cached_vec_bin"),
            mk_item(
                "decode_cached_vec_bin",
                decode_cached_id,
                &interns,
                &["make_vec_bin", "vec_bin_clone", "hb_get_cloned"],
            ),
        );
        table.insert(
            JsName::from("mutates_owned_vec"),
            mk_item("mutates_owned_vec", mut_owned_id, &interns, &[]),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("comp"), Ok(comp_fn));
        funcs.insert(JsName::from("vec_bin_clone"), Ok(vec_clone_fn.clone()));
        funcs.insert(JsName::from("clone_clos"), Ok(clone_clos_fn.clone()));
        funcs.insert(JsName::from("hb_get_cloned"), Ok(get_cloned_fn.clone()));
        funcs.insert(JsName::from("make_vec_bin"), Ok(make_vec_fn.clone()));
        funcs.insert(JsName::from("eval_slot_vec_bin"), Ok(build_eval_slot()));
        funcs.insert(
            JsName::from("decode_cached_vec_bin"),
            Ok(build_decode_cached()),
        );
        funcs.insert(JsName::from("mutates_owned_vec"), Ok(mut_owned_fn.clone()));

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let mut items_idx = ItemIndex::new();
        items_idx.insert(
            clone_clos_id,
            ItemEntry {
                name: "clone_clos".to_owned(),
                params: Some(2),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![clone_clos_ty, ref_vec_bin_ty],
                result: Some(vec_bin_ty),
            },
        );

        let touched = run_pre_post_repr_zero_copy(&mut table, &mut funcs, &live, &items_idx, heap);
        let target_name = if matches!(
            mode,
            Mode::PositiveDecodeCached | Mode::NegativeSameDepValSlot
        ) {
            JsName::from("decode_cached_vec_bin")
        } else {
            JsName::from("eval_slot_vec_bin")
        };
        let out_fn = (*funcs[&target_name].as_ref().unwrap()).clone();
        let out_interns = table[&target_name].jir.interns().unwrap().clone();
        (touched, out_fn, out_interns)
    };

    let heap_ok = native_heap_plan();

    // Positive A1: standalone eval_slot on Vec<Bin> with copy_nonoverlapping reader.
    let (touched_a1, fn_a1, ins_a1) =
        run_case(Mode::PositiveReadOnlyAndCopyNonOverlapping, &heap_ok);
    assert!(
        touched_a1.contains(&JsName::from("eval_slot_vec_bin")),
        "standalone eval_slot on read-only Vec<Bin> must elide HostBox clones"
    );
    assert!(func_has_intrinsic(&fn_a1, &ins_a1, HostIntrinsic::RawToJs));
    assert!(func_has_intrinsic(
        &fn_a1,
        &ins_a1,
        HostIntrinsic::RawFromJs
    ));
    assert!(!func_has_intrinsic(&fn_a1, &ins_a1, HostIntrinsic::BoxNew));
    assert!(!func_has_intrinsic(&fn_a1, &ins_a1, HostIntrinsic::BoxRef));
    assert!(!func_has_intrinsic(&fn_a1, &ins_a1, HostIntrinsic::BoxVal));
    let still_calls_clone = fn_a1.blocks.iter().any(|blk| {
        blk.all_ops().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } if ins_a1.str(*link_name) == Some("vec_bin_clone")
            )
        })
    });
    assert!(!still_calls_clone, "dead Vec::clone call must be removed");

    // Positive A2: standalone decode_cached with distinct dep_slot != val_slot.
    let (touched_a2, fn_a2, ins_a2) = run_case(Mode::PositiveDecodeCached, &heap_ok);
    assert!(touched_a2.contains(&JsName::from("decode_cached_vec_bin")));
    assert!(func_has_intrinsic(&fn_a2, &ins_a2, HostIntrinsic::RawToJs));
    assert!(func_has_intrinsic(
        &fn_a2,
        &ins_a2,
        HostIntrinsic::RawFromJs
    ));
    assert!(!func_has_intrinsic(&fn_a2, &ins_a2, HostIntrinsic::BoxNew));

    // Negative A3: direct mutation in caller must fail closed.
    let (touched_a3, _, _) = run_case(Mode::NegativeDirectMutate, &heap_ok);
    assert!(touched_a3.is_empty(), "mutated cached Vec must fail closed");

    // Negative A4: owned-param `render_pure` mutator must fail closed.
    let (touched_a4, _, _) = run_case(Mode::NegativeOwnedParamMutate, &heap_ok);
    assert!(
        touched_a4.is_empty(),
        "cached Vec passed by value to mutating render_pure helper must fail closed"
    );

    // Negative A5: external `BoxMut` on same slot must fail closed.
    let (touched_a5, _, _) = run_case(Mode::NegativeAliasBoxMut, &heap_ok);
    assert!(
        touched_a5.is_empty(),
        "slot with external BoxMut consumer must fail closed"
    );

    // Negative A6: caller passing `dep_slot == val_slot` must fail closed.
    let (touched_a6, _, _) = run_case(Mode::NegativeSameDepValSlot, &heap_ok);
    assert!(
        touched_a6.is_empty(),
        "decode_cached called with dep_slot == val_slot must fail closed"
    );

    // Negative A7: `native_vec_enabled = false` or `non_rc_raw_alloc_reachable = true` must
    // fail closed because `Vec<Bin>` still needs observable drop glue!
    let heap_no_vec = native_heap_plan().with_native_vec(false);
    assert!(
        run_case(Mode::PositiveReadOnlyAndCopyNonOverlapping, &heap_no_vec)
            .0
            .is_empty(),
        "native_vec_enabled=false must fail closed"
    );
    let heap_raw_alloc =
        native_heap_plan().with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General);
    assert!(
        run_case(Mode::PositiveReadOnlyAndCopyNonOverlapping, &heap_raw_alloc)
            .0
            .is_empty(),
        "non_rc_raw_alloc_reachable=true must fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers inlined Vec<Element> inline cell Vec::clone + JSX VecArr positive vs escaping VecArr negative"
)]
fn elides_inlined_vec_element_with_inline_clone_and_jsx_vecarr_and_rejects_escaping_vecarr() {
    use mires_object::jir::types::DropKind;

    let mut interns = base_interns();
    let plain_js = |id: TypeId, is_indirect: bool, needs_clone: bool| JsFacts {
        is_indirect,
        needs_clone,
        ..JsFacts::plain(id)
    };

    let vec_el_ty = TypeId(220);
    let ref_vec_el_ty = TypeId(221);
    let mut_ref_vec_el_ty = TypeId(222);
    let slice_el_ty = TypeId(223);
    let raw_mut_el_ty = TypeId(224);
    let mut_ref_u32_ty = TypeId(225);
    let clone_clos_ty = TypeId(226);

    let s_vec = interns.intern_str("Vec");
    let s_len = interns.intern_str("len");
    let s_copy_no = interns.intern_str("copy_nonoverlapping");

    let mut vec_desc = TypeDescriptor {
        id: vec_el_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 220,
            },
            args: vec![JS_VAL], // `Element` is host-handle-like (`JS_VAL`)!
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_len),
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(vec_el_ty, true, true),
    };
    vec_desc.layout.drop = DropKind::Own;
    interns.intern_type(vec_desc);

    for (id, pointee, mutable, form) in [
        (ref_vec_el_ty, vec_el_ty, false, PointerForm::Thin),
        (mut_ref_vec_el_ty, vec_el_ty, true, PointerForm::Thin),
        (mut_ref_u32_ty, U32, true, PointerForm::Slot),
    ] {
        let mut d = TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(id, false, false),
        };
        d.js.shape = JsShape::Pointer(form);
        interns.intern_type(d);
    }
    let mut sl = TypeDescriptor {
        id: slice_el_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: JS_VAL,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(slice_el_ty, false, false),
    };
    sl.js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.intern_type(sl);
    let mut rm = TypeDescriptor {
        id: raw_mut_el_ty,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: JS_VAL,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(raw_mut_el_ty, false, false),
    };
    rm.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.intern_type(rm);

    let clone_clos_def = DefinitionId {
        crate_id: 2,
        local_hash: 226,
    };
    interns.intern_type(TypeDescriptor {
        id: clone_clos_ty,
        name: None,
        kind: TypeKind::Closure {
            def: clone_clos_def,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::zst(),
        js: plain_js(clone_clos_ty, false, false),
    });

    let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
    let jsx_bytes = interns.intern_bytes(&encode_extern("react/jsx-runtime", "jsx"));
    let ext_mut_bytes = interns.intern_bytes(&encode_extern("external-lib", "mutateArray"));
    let s_slotget = interns.intern_str("mires.host.slotget");
    let s_slotset = interns.intern_str("mires.host.slotset");
    let s_boxnew = interns.intern_str("mires.host.boxnew");
    let s_boxref = interns.intern_str("mires.host.boxref");
    let s_vecarr = interns.intern_str("mires.host.vecarr");
    let s_objlit = interns.intern_str("mires.host.objlit");
    let s_dummy = interns.intern_str("dummy");

    let clone_clos_id = ItemId {
        definition: clone_clos_def,
        instantiation: clone_clos_ty.0,
    };
    let comp_id = mk_id(400);

    let clone_clos_fn = {
        let mut b = FuncBuilder::new(
            clone_clos_id,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![clone_clos_ty, ref_vec_el_ty],
                result: vec_el_ty,
            },
        );
        let e = FuncBuilder::ENTRY;
        let _env = b.param(clone_clos_ty, O);
        let pr = b.param(ref_vec_el_ty, O);
        let len = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(401),
                    link_name: s_dummy,
                },
                args: vec![pr],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(402),
                    link_name: s_dummy,
                },
                args: vec![len],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
            },
            vec_el_ty,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("clone_clos verifies")
    };

    let run_inlined = |escape_vecarr: bool| -> (BTreeSet<JsName>, VerifiedFunc<PreAbi>, Interns) {
        let mut b = FuncBuilder::new(
            comp_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![BOOL],
                result: JS_VAL,
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_dirty = b.param(BOOL, O);
        let n2 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let s0 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let cache = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(410),
                    link_name: s_dummy,
                },
                args: vec![n2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            O,
        );

        let miss_bb = b.block();
        let copy_bb = b.block();
        let store_bb = b.block();
        let hit_bb = b.block();
        let join_bb = b.block();
        let j_vec = b.block_param(join_bb, vec_el_ty, O);

        b.terminate(
            e,
            RTerm::Switch {
                scrut: p_dirty,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(miss_bb),
                }],
                default: BlockTarget::bare(hit_bb),
            },
        );

        // Miss branch: build `val: Vec<Element>`, then inline cell-backed `Vec::clone`
        // (`NativeVecWithCapacity` + `copy_nonoverlapping` + `.len` store) -> `BoxNew` -> `SlotSet`.
        let val = b.op(
            miss_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(411),
                    link_name: s_dummy,
                },
                args: vec![n2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
            },
            vec_el_ty,
            O,
        );
        let ref_val = b.op(
            miss_bb,
            OpKind::BorrowView {
                root: Root::Value(val),
                path: Vec::new(),
                mutable: false,
            },
            ref_vec_el_ty,
            O,
        );
        let src_slice = b.op(
            miss_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(412),
                    link_name: s_dummy,
                },
                args: vec![ref_val],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            slice_el_ty,
            O,
        );
        let len = b.op(
            miss_bb,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: src_slice,
                ty: slice_el_ty,
            },
            U32,
            O,
        );
        let r0 = b.op(
            miss_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(413),
                    link_name: s_dummy,
                },
                args: vec![len],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
            },
            vec_el_ty,
            O,
        );
        let c_r = b.cell(vec_el_ty, false, O);
        b.effect(miss_bb, OpKind::CellAlloc(c_r), O);
        b.effect(miss_bb, OpKind::CellStore { cell: c_r, v: r0 }, O);
        let gt0 = b.op(
            miss_bb,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: len,
                r: s0,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            miss_bb,
            RTerm::Switch {
                scrut: gt0,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(copy_bb),
                }],
                default: BlockTarget::bare(store_bb),
            },
        );

        let dst_ref = b.op(
            copy_bb,
            OpKind::BorrowView {
                root: Root::Cell(c_r),
                path: Vec::new(),
                mutable: true,
            },
            mut_ref_vec_el_ty,
            O,
        );
        let dst_ptr = b.op(
            copy_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(414),
                    link_name: s_dummy,
                },
                args: vec![dst_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
            },
            raw_mut_el_ty,
            O,
        );
        b.effect(
            copy_bb,
            OpKind::Intrinsic {
                name: s_copy_no,
                types: vec![JS_VAL],
                fallback: None,
                args: vec![src_slice, dst_ptr, len],
                track_caller: CallerLocation::None,
            },
            O,
        );
        let len_ptr = b.op(
            copy_bb,
            OpKind::BorrowView {
                root: Root::Cell(c_r),
                path: vec![Proj::Field { field: 0, ty: U32 }],
                mutable: true,
            },
            mut_ref_u32_ty,
            O,
        );
        b.effect(
            copy_bb,
            OpKind::StoreThrough {
                ptr: len_ptr,
                v: len,
            },
            O,
        );
        b.terminate(copy_bb, RTerm::Goto(BlockTarget::bare(store_bb)));

        let r_final = b.op(store_bb, OpKind::CellLoad(c_r), vec_el_ty, O);
        let boxed = b.op(
            store_bb,
            zc_marker(s_boxnew, s_dummy, vec![r_final], 415),
            JS_VAL,
            O,
        );
        b.effect(
            store_bb,
            zc_marker(s_slotset, s_dummy, vec![cache, s0, boxed], 416),
            O,
        );
        b.terminate(store_bb, RTerm::Goto(BlockTarget::new(join_bb, vec![val])));

        // Hit branch: `BoxRef(SlotGet(cache, 0), clone_clos)`.
        let raw = b.op(
            hit_bb,
            zc_marker(s_slotget, s_dummy, vec![cache, s0], 417),
            JS_VAL,
            O,
        );
        let clos = b.op(
            hit_bb,
            OpKind::Aggregate {
                ty: clone_clos_ty,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            clone_clos_ty,
            O,
        );
        let loaded = b.op(
            hit_bb,
            zc_marker(s_boxref, s_dummy, vec![raw, clos], 418),
            vec_el_ty,
            O,
        );
        b.terminate(hit_bb, RTerm::Goto(BlockTarget::new(join_bb, vec![loaded])));

        // Join: `vecarr(j_vec)` -> either `ObjLit` -> `jsx(...)` OR escaping extern call!
        let arr = b.op(
            join_bb,
            zc_marker(s_vecarr, s_dummy, vec![j_vec], 419),
            JS_VAL,
            O,
        );
        let out_el = if escape_vecarr {
            b.op(
                join_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(420),
                        link_name: s_dummy,
                    },
                    args: vec![arr],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(ext_mut_bytes)),
                },
                JS_VAL,
                O,
            )
        } else {
            let props = b.op(
                join_bb,
                zc_marker(s_objlit, s_dummy, vec![arr], 421),
                JS_VAL,
                O,
            );
            b.op(
                join_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(422),
                        link_name: s_dummy,
                    },
                    args: vec![props],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(jsx_bytes)),
                },
                JS_VAL,
                O,
            )
        };
        b.terminate(join_bb, RTerm::Return(Some(out_el)));

        let comp_fn = b
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("comp verifies");
        let mut table = BTreeMap::new();
        let mut comp_item = mk_item("sheet_comp", comp_id, &interns, &["clone_clos"]);
        comp_item.linkage = Linkage::rooted("sheet_comp".into());
        table.insert(JsName::from("sheet_comp"), comp_item);
        table.insert(
            JsName::from("clone_clos"),
            mk_item("clone_clos", clone_clos_id, &interns, &[]),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("sheet_comp"), Ok(comp_fn));
        funcs.insert(JsName::from("clone_clos"), Ok(clone_clos_fn.clone()));
        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let mut items_idx = ItemIndex::new();
        items_idx.insert(
            clone_clos_id,
            ItemEntry {
                name: "clone_clos".to_owned(),
                params: Some(2),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![clone_clos_ty, ref_vec_el_ty],
                result: Some(vec_el_ty),
            },
        );
        let heap = native_heap_plan();
        let touched = run_pre_post_repr_zero_copy(&mut table, &mut funcs, &live, &items_idx, &heap);
        let out_fn = (*funcs[&JsName::from("sheet_comp")].as_ref().unwrap()).clone();
        let out_ins = table[&JsName::from("sheet_comp")]
            .jir
            .interns()
            .unwrap()
            .clone();
        (touched, out_fn, out_ins)
    };

    // Positive: VecArr -> ObjLit -> jsx() must elide inline Vec::clone + HostBox!
    let (touched_ok, fn_ok, ins_ok) = run_inlined(false);
    assert!(
        touched_ok.contains(&JsName::from("sheet_comp")),
        "inlined Vec<Element> with JSX VecArr must elide inline Vec::clone + HostBox"
    );
    assert!(func_has_intrinsic(&fn_ok, &ins_ok, HostIntrinsic::RawToJs));
    assert!(func_has_intrinsic(
        &fn_ok,
        &ins_ok,
        HostIntrinsic::RawFromJs
    ));
    assert!(!func_has_intrinsic(&fn_ok, &ins_ok, HostIntrinsic::BoxNew));
    assert!(!func_has_intrinsic(&fn_ok, &ins_ok, HostIntrinsic::BoxRef));
    let has_copy_no = fn_ok.blocks.iter().any(|blk| {
        blk.all_ops().any(|op| {
            matches!(&op.kind, OpKind::Intrinsic { name, .. } if ins_ok.str(*name) == Some("copy_nonoverlapping"))
        })
    });
    assert!(
        !has_copy_no,
        "dead inline Vec::clone copy_nonoverlapping must be removed"
    );

    // Negative: VecArr escaping to arbitrary extern JS call must fail closed!
    let (touched_bad, _, _) = run_inlined(true);
    assert!(
        touched_bad.is_empty(),
        "VecArr escaping to non-JSX extern JS call must fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers PartialEq BoxRef rewrite + dep-slot copy, Copy struct BoxVal elision, and tuple Aggregate clone elision"
)]
fn elides_partial_eq_eval_slot_with_dep_slot_copy_and_copy_struct_and_tuple_clone() {
    use mires_object::jir::types::DropKind;

    let mut interns = base_interns();
    let plain_js = |id: TypeId, is_indirect: bool, needs_clone: bool| JsFacts {
        is_indirect,
        needs_clone,
        ..JsFacts::plain(id)
    };

    let vec_u32_ty = TypeId(240);
    let ref_vec_u32_ty = TypeId(241);
    let pair_vec_ty = TypeId(242);
    let quote_ty = TypeId(243);
    let eq_clos_ty = TypeId(244);
    let ref_eq_clos_ty = TypeId(245);
    let clone_clos_ty = TypeId(246);

    let s_vec = interns.intern_str("Vec");
    let s_len = interns.intern_str("len");
    let s_quote = interns.intern_str("Quote");
    let s_a = interns.intern_str("a");
    let s_b = interns.intern_str("b");

    let mut vec_desc = TypeDescriptor {
        id: vec_u32_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 240,
            },
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_len),
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(vec_u32_ty, true, true),
    };
    vec_desc.layout.drop = DropKind::Own;
    interns.intern_type(vec_desc);

    let mut rvec = TypeDescriptor {
        id: ref_vec_u32_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: vec_u32_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(ref_vec_u32_ty, false, false),
    };
    rvec.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(rvec);

    let mut pair_desc = TypeDescriptor {
        id: pair_vec_ty,
        name: None,
        kind: TypeKind::Tuple(vec![vec_u32_ty, vec_u32_ty]),
        layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(pair_vec_ty, true, true),
    };
    pair_desc.layout.drop = DropKind::Structural;
    interns.intern_type(pair_desc);

    // `Copy` struct (`!needs_clone`, `DropKind::None`).
    interns.intern_type(TypeDescriptor {
        id: quote_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 243,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_quote,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_a),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_b),
                        ty: U32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(quote_ty, true, false),
    });

    let eq_clos_def = DefinitionId {
        crate_id: 3,
        local_hash: 244,
    };
    interns.intern_type(TypeDescriptor {
        id: eq_clos_ty,
        name: None,
        kind: TypeKind::Closure {
            def: eq_clos_def,
            upvars: vec![ref_vec_u32_ty],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: ref_vec_u32_ty,
                offset: 0,
            }])),
            ..plain_js(eq_clos_ty, true, true)
        },
    });
    let mut req_clos = TypeDescriptor {
        id: ref_eq_clos_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: eq_clos_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(ref_eq_clos_ty, false, false),
    };
    req_clos.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(req_clos);

    let clone_clos_def = DefinitionId {
        crate_id: 3,
        local_hash: 246,
    };
    interns.intern_type(TypeDescriptor {
        id: clone_clos_ty,
        name: None,
        kind: TypeKind::Closure {
            def: clone_clos_def,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::zst(),
        js: plain_js(clone_clos_ty, false, false),
    });

    let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
    let s_slotget = interns.intern_str("mires.host.slotget");
    let s_slotset = interns.intern_str("mires.host.slotset");
    let s_stricteq = interns.intern_str("mires.host.stricteq");
    let s_init = interns.intern_str("mires.host.init");
    let s_boxnew = interns.intern_str("mires.host.boxnew");
    let s_boxref = interns.intern_str("mires.host.boxref");
    let s_boxval = interns.intern_str("mires.host.boxval");
    let s_dummy = interns.intern_str("dummy");
    let s_vec_clone = interns.intern_str("vec_u32_clone");

    let vec_clone_id = mk_id(500);
    let eq_clos_id = ItemId {
        definition: eq_clos_def,
        instantiation: eq_clos_ty.0,
    };
    let clone_clos_id = ItemId {
        definition: clone_clos_def,
        instantiation: clone_clos_ty.0,
    };
    let comp_peq_id = mk_id(501);
    let comp_copy_tuple_id = mk_id(502);

    let vec_clone_fn = {
        let mut b = FuncBuilder::new(
            vec_clone_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![ref_vec_u32_ty],
                result: vec_u32_ty,
            },
        );
        let e = FuncBuilder::ENTRY;
        let pr = b.param(ref_vec_u32_ty, O);
        let n = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(510),
                    link_name: s_dummy,
                },
                args: vec![pr],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(511),
                    link_name: s_dummy,
                },
                args: vec![n],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
            },
            vec_u32_ty,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("vec_clone verifies")
    };

    // `eq_clos_fn(&EqClos, &Vec<u32>) -> bool`: compares lengths read-only.
    let eq_clos_fn = {
        let mut b = FuncBuilder::new(
            eq_clos_id,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![ref_eq_clos_ty, ref_vec_u32_ty],
                result: BOOL,
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_env = b.param(ref_eq_clos_ty, O);
        let p_prev = b.param(ref_vec_u32_ty, O);
        let env_val = b.op(e, OpKind::Deref(p_env), eq_clos_ty, O);
        let cur_ref = b.op(
            e,
            OpKind::Field {
                base: env_val,
                variant: None,
                field: 0,
            },
            ref_vec_u32_ty,
            O,
        );
        let l1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(512),
                    link_name: s_dummy,
                },
                args: vec![p_prev],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );
        let l2 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(513),
                    link_name: s_dummy,
                },
                args: vec![cur_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );
        let eq = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: l1,
                r: l2,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(eq)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("eq_clos verifies")
    };

    let clone_clos_fn = {
        let mut b = FuncBuilder::new(
            clone_clos_id,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![clone_clos_ty, ref_vec_u32_ty],
                result: vec_u32_ty,
            },
        );
        let e = FuncBuilder::ENTRY;
        let _env = b.param(clone_clos_ty, O);
        let pr = b.param(ref_vec_u32_ty, O);
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: vec_clone_id,
                    link_name: s_vec_clone,
                },
                args: vec![pr],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            vec_u32_ty,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("clone_clos verifies")
    };

    // C1: Inlined `MemoEvalForPartialEq` with `HostIntrinsic::Init` sentinel, `BoxRef(prev, eq_clos)`,
    // AND downstream dep-slot copy `c[1] = c[0]; c[1] === c[0]`.
    let comp_peq_fn = {
        let mut b = FuncBuilder::new(
            comp_peq_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![BOOL],
                result: U32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_dirty = b.param(BOOL, O);
        let n2 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let s0 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let s1 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let cache = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(520),
                    link_name: s_dummy,
                },
                args: vec![n2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            O,
        );

        let miss_bb = b.block();
        let eq_bb = b.block();
        let store_bb = b.block();
        let hit_bb = b.block();
        let join_bb = b.block();
        let j_v = b.block_param(join_bb, vec_u32_ty, O);

        b.terminate(
            e,
            RTerm::Switch {
                scrut: p_dirty,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(miss_bb),
                }],
                default: BlockTarget::bare(hit_bb),
            },
        );
        let val = b.op(
            miss_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(521),
                    link_name: s_dummy,
                },
                args: vec![n2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
            },
            vec_u32_ty,
            O,
        );
        let prev = b.op(
            miss_bb,
            zc_marker(s_slotget, s_dummy, vec![cache, s0], 522),
            JS_VAL,
            O,
        );
        let sent = b.op(
            miss_bb,
            zc_marker(s_init, s_dummy, Vec::new(), 523),
            JS_VAL,
            O,
        );
        let is_sent = b.op(
            miss_bb,
            zc_marker(s_stricteq, s_dummy, vec![prev, sent], 524),
            BOOL,
            O,
        );
        b.terminate(
            miss_bb,
            RTerm::Switch {
                scrut: is_sent,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(store_bb),
                }],
                default: BlockTarget::bare(eq_bb),
            },
        );

        let val_ref = b.op(
            eq_bb,
            OpKind::BorrowView {
                root: Root::Value(val),
                path: Vec::new(),
                mutable: false,
            },
            ref_vec_u32_ty,
            O,
        );
        let eq_clos = b.op(
            eq_bb,
            OpKind::Aggregate {
                ty: eq_clos_ty,
                variant: 0,
                active_field: None,
                fields: vec![val_ref],
            },
            eq_clos_ty,
            O,
        );
        let keep_prev = b.op(
            eq_bb,
            zc_marker(s_boxref, s_dummy, vec![prev, eq_clos], 525),
            BOOL,
            O,
        );
        b.terminate(
            eq_bb,
            RTerm::Switch {
                scrut: keep_prev,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::new(join_bb, vec![val]),
                }],
                default: BlockTarget::bare(store_bb),
            },
        );

        let val_ref2 = b.op(
            store_bb,
            OpKind::BorrowView {
                root: Root::Value(val),
                path: Vec::new(),
                mutable: false,
            },
            ref_vec_u32_ty,
            O,
        );
        let cloned = b.op(
            store_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: vec_clone_id,
                    link_name: s_vec_clone,
                },
                args: vec![val_ref2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            vec_u32_ty,
            O,
        );
        let boxed = b.op(
            store_bb,
            zc_marker(s_boxnew, s_dummy, vec![cloned], 526),
            JS_VAL,
            O,
        );
        b.effect(
            store_bb,
            zc_marker(s_slotset, s_dummy, vec![cache, s0, boxed], 527),
            O,
        );
        b.terminate(store_bb, RTerm::Goto(BlockTarget::new(join_bb, vec![val])));

        let raw = b.op(
            hit_bb,
            zc_marker(s_slotget, s_dummy, vec![cache, s0], 528),
            JS_VAL,
            O,
        );
        let cclos = b.op(
            hit_bb,
            OpKind::Aggregate {
                ty: clone_clos_ty,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            clone_clos_ty,
            O,
        );
        let loaded = b.op(
            hit_bb,
            zc_marker(s_boxref, s_dummy, vec![raw, cclos], 529),
            vec_u32_ty,
            O,
        );
        b.terminate(hit_bb, RTerm::Goto(BlockTarget::new(join_bb, vec![loaded])));

        // Downstream dep-slot copy: `w = c[0]; dep = c[1]; _ = (dep === w); c[1] = w;`
        let w = b.op(
            join_bb,
            zc_marker(s_slotget, s_dummy, vec![cache, s0], 530),
            JS_VAL,
            O,
        );
        let prev_dep = b.op(
            join_bb,
            zc_marker(s_slotget, s_dummy, vec![cache, s1], 531),
            JS_VAL,
            O,
        );
        let _dep_eq = b.op(
            join_bb,
            zc_marker(s_stricteq, s_dummy, vec![prev_dep, w], 532),
            BOOL,
            O,
        );
        b.effect(
            join_bb,
            zc_marker(s_slotset, s_dummy, vec![cache, s1, w], 533),
            O,
        );
        let jr = b.op(
            join_bb,
            OpKind::BorrowView {
                root: Root::Value(j_v),
                path: Vec::new(),
                mutable: false,
            },
            ref_vec_u32_ty,
            O,
        );
        let out_len = b.op(
            join_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(534),
                    link_name: s_dummy,
                },
                args: vec![jr],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );
        b.terminate(join_bb, RTerm::Return(Some(out_len)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("comp_peq verifies")
    };

    // C2 + C3: Single component with BOTH a Copy struct (`Quote`, `BoxNew(q)` + `BoxVal`) at
    // slot 0 AND a tuple `(Vec<u32>, Vec<u32>)` with `Aggregate([clone(&h.0), clone(&h.1)])`
    // at slot 1!
    let pair_clone_def = DefinitionId {
        crate_id: 3,
        local_hash: 248,
    };
    let pair_clone_clos_ty = TypeId(248);
    let ref_pair_ty = TypeId(249);
    interns.intern_type(TypeDescriptor {
        id: pair_clone_clos_ty,
        name: None,
        kind: TypeKind::Closure {
            def: pair_clone_def,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::zst(),
        js: plain_js(pair_clone_clos_ty, false, false),
    });
    let mut rpair = TypeDescriptor {
        id: ref_pair_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: pair_vec_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(ref_pair_ty, false, false),
    };
    rpair.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.intern_type(rpair);

    let pair_clone_id = ItemId {
        definition: pair_clone_def,
        instantiation: pair_clone_clos_ty.0,
    };
    let pair_clone_fn = {
        let mut b = FuncBuilder::new(
            pair_clone_id,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![pair_clone_clos_ty, ref_pair_ty],
                result: pair_vec_ty,
            },
        );
        let e = FuncBuilder::ENTRY;
        let _env = b.param(pair_clone_clos_ty, O);
        let rp = b.param(ref_pair_ty, O);
        let r0 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(rp),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: vec_u32_ty,
                    },
                ],
                mutable: false,
            },
            ref_vec_u32_ty,
            O,
        );
        let r1 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(rp),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 1,
                        ty: vec_u32_ty,
                    },
                ],
                mutable: false,
            },
            ref_vec_u32_ty,
            O,
        );
        let c0 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: vec_clone_id,
                    link_name: s_vec_clone,
                },
                args: vec![r0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            vec_u32_ty,
            O,
        );
        let c1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: vec_clone_id,
                    link_name: s_vec_clone,
                },
                args: vec![r1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            vec_u32_ty,
            O,
        );
        let agg = b.op(
            e,
            OpKind::Aggregate {
                ty: pair_vec_ty,
                variant: 0,
                active_field: None,
                fields: vec![c0, c1],
            },
            pair_vec_ty,
            O,
        );
        b.terminate(e, RTerm::Return(Some(agg)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("pair_clone verifies")
    };

    let comp_copy_tuple_fn = {
        let mut b = FuncBuilder::new(
            comp_copy_tuple_id,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![BOOL, U32],
                result: U32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_dirty = b.param(BOOL, O);
        let p_x = b.param(U32, O);
        let n2 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let s0 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let s1 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let cache = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(540),
                    link_name: s_dummy,
                },
                args: vec![n2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            O,
        );
        let m0 = b.block();
        let h0 = b.block();
        let j0 = b.block();
        let q_val = b.block_param(j0, quote_ty, O);
        let m1 = b.block();
        let h1 = b.block();
        let j1 = b.block();
        let pair_val = b.block_param(j1, pair_vec_ty, O);

        // Slot 0: Copy struct `Quote` (`BoxNew(q)` + `BoxVal(raw)`).
        b.terminate(
            e,
            RTerm::Switch {
                scrut: p_dirty,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(m0),
                }],
                default: BlockTarget::bare(h0),
            },
        );
        let q = b.op(
            m0,
            OpKind::Aggregate {
                ty: quote_ty,
                variant: 0,
                active_field: None,
                fields: vec![p_x, n2],
            },
            quote_ty,
            O,
        );
        let q_box = b.op(m0, zc_marker(s_boxnew, s_dummy, vec![q], 541), JS_VAL, O);
        b.effect(
            m0,
            zc_marker(s_slotset, s_dummy, vec![cache, s0, q_box], 542),
            O,
        );
        b.terminate(m0, RTerm::Goto(BlockTarget::new(j0, vec![q])));

        let q_raw = b.op(
            h0,
            zc_marker(s_slotget, s_dummy, vec![cache, s0], 543),
            JS_VAL,
            O,
        );
        let q_hit = b.op(
            h0,
            zc_marker(s_boxval, s_dummy, vec![q_raw], 544),
            quote_ty,
            O,
        );
        b.terminate(h0, RTerm::Goto(BlockTarget::new(j0, vec![q_hit])));

        let q_a = b.op(
            j0,
            OpKind::Field {
                base: q_val,
                variant: None,
                field: 0,
            },
            U32,
            O,
        );

        // Slot 1: Tuple `(Vec<u32>, Vec<u32>)` with `Aggregate([clone(&p.0), clone(&p.1)])`.
        b.terminate(
            j0,
            RTerm::Switch {
                scrut: p_dirty,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(m1),
                }],
                default: BlockTarget::bare(h1),
            },
        );
        let v0 = b.op(
            m1,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(545),
                    link_name: s_dummy,
                },
                args: vec![q_a],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
            },
            vec_u32_ty,
            O,
        );
        let v1 = b.op(
            m1,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(546),
                    link_name: s_dummy,
                },
                args: vec![n2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
            },
            vec_u32_ty,
            O,
        );
        let pair = b.op(
            m1,
            OpKind::Aggregate {
                ty: pair_vec_ty,
                variant: 0,
                active_field: None,
                fields: vec![v0, v1],
            },
            pair_vec_ty,
            O,
        );
        let rp0 = b.op(
            m1,
            OpKind::BorrowView {
                root: Root::Value(pair),
                path: vec![Proj::Field {
                    field: 0,
                    ty: vec_u32_ty,
                }],
                mutable: false,
            },
            ref_vec_u32_ty,
            O,
        );
        let rp1 = b.op(
            m1,
            OpKind::BorrowView {
                root: Root::Value(pair),
                path: vec![Proj::Field {
                    field: 1,
                    ty: vec_u32_ty,
                }],
                mutable: false,
            },
            ref_vec_u32_ty,
            O,
        );
        let cl0 = b.op(
            m1,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: vec_clone_id,
                    link_name: s_vec_clone,
                },
                args: vec![rp0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            vec_u32_ty,
            O,
        );
        let cl1 = b.op(
            m1,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: vec_clone_id,
                    link_name: s_vec_clone,
                },
                args: vec![rp1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            vec_u32_ty,
            O,
        );
        let pair_cloned = b.op(
            m1,
            OpKind::Aggregate {
                ty: pair_vec_ty,
                variant: 0,
                active_field: None,
                fields: vec![cl0, cl1],
            },
            pair_vec_ty,
            O,
        );
        let p_box = b.op(
            m1,
            zc_marker(s_boxnew, s_dummy, vec![pair_cloned], 547),
            JS_VAL,
            O,
        );
        b.effect(
            m1,
            zc_marker(s_slotset, s_dummy, vec![cache, s1, p_box], 548),
            O,
        );
        b.terminate(m1, RTerm::Goto(BlockTarget::new(j1, vec![pair])));

        let p_raw = b.op(
            h1,
            zc_marker(s_slotget, s_dummy, vec![cache, s1], 549),
            JS_VAL,
            O,
        );
        let pc = b.op(
            h1,
            OpKind::Aggregate {
                ty: pair_clone_clos_ty,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            pair_clone_clos_ty,
            O,
        );
        let p_hit = b.op(
            h1,
            zc_marker(s_boxref, s_dummy, vec![p_raw, pc], 550),
            pair_vec_ty,
            O,
        );
        b.terminate(h1, RTerm::Goto(BlockTarget::new(j1, vec![p_hit])));

        let p0 = b.op(
            j1,
            OpKind::Field {
                base: pair_val,
                variant: None,
                field: 0,
            },
            vec_u32_ty,
            O,
        );
        let p0r = b.op(
            j1,
            OpKind::BorrowView {
                root: Root::Value(p0),
                path: Vec::new(),
                mutable: false,
            },
            ref_vec_u32_ty,
            O,
        );
        let out = b.op(
            j1,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(551),
                    link_name: s_dummy,
                },
                args: vec![p0r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );
        b.terminate(j1, RTerm::Return(Some(out)));
        b.finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("comp_copy_tuple verifies")
    };

    let mut table = BTreeMap::new();
    let mut peq_item = mk_item(
        "comp_peq",
        comp_peq_id,
        &interns,
        &["vec_u32_clone", "eq_clos", "clone_clos"],
    );
    peq_item.linkage = Linkage::rooted("comp_peq".into());
    table.insert(JsName::from("comp_peq"), peq_item);
    let mut ct_item = mk_item(
        "comp_copy_tuple",
        comp_copy_tuple_id,
        &interns,
        &["vec_u32_clone", "pair_clone"],
    );
    ct_item.linkage = Linkage::rooted("comp_copy_tuple".into());
    table.insert(JsName::from("comp_copy_tuple"), ct_item);
    table.insert(
        JsName::from("vec_u32_clone"),
        mk_item("vec_u32_clone", vec_clone_id, &interns, &[]),
    );
    table.insert(
        JsName::from("eq_clos"),
        mk_item("eq_clos", eq_clos_id, &interns, &[]),
    );
    table.insert(
        JsName::from("clone_clos"),
        mk_item("clone_clos", clone_clos_id, &interns, &["vec_u32_clone"]),
    );
    table.insert(
        JsName::from("pair_clone"),
        mk_item("pair_clone", pair_clone_id, &interns, &["vec_u32_clone"]),
    );

    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::from("comp_peq"), Ok(comp_peq_fn));
    funcs.insert(JsName::from("comp_copy_tuple"), Ok(comp_copy_tuple_fn));
    funcs.insert(JsName::from("vec_u32_clone"), Ok(vec_clone_fn));
    funcs.insert(JsName::from("eq_clos"), Ok(eq_clos_fn));
    funcs.insert(JsName::from("clone_clos"), Ok(clone_clos_fn));
    funcs.insert(JsName::from("pair_clone"), Ok(pair_clone_fn));

    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let mut items_idx = ItemIndex::new();
    items_idx.insert(
        eq_clos_id,
        ItemEntry {
            name: "eq_clos".to_owned(),
            params: Some(2),
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
            arguments: vec![ref_eq_clos_ty, ref_vec_u32_ty],
            result: Some(BOOL),
        },
    );
    items_idx.insert(
        clone_clos_id,
        ItemEntry {
            name: "clone_clos".to_owned(),
            params: Some(2),
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
            arguments: vec![clone_clos_ty, ref_vec_u32_ty],
            result: Some(vec_u32_ty),
        },
    );
    items_idx.insert(
        pair_clone_id,
        ItemEntry {
            name: "pair_clone".to_owned(),
            params: Some(2),
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
            arguments: vec![pair_clone_clos_ty, ref_pair_ty],
            result: Some(pair_vec_ty),
        },
    );

    let heap = native_heap_plan();
    let touched = run_pre_post_repr_zero_copy(&mut table, &mut funcs, &live, &items_idx, &heap);

    // Verify PartialEq rewrite: zero BoxNew/BoxRef, direct call to `eq_clos`, has RawToJs/RawFromJs.
    assert!(touched.contains(&JsName::from("comp_peq")));
    let peq_fn = funcs[&JsName::from("comp_peq")].as_ref().unwrap();
    let peq_ins = table[&JsName::from("comp_peq")].jir.interns().unwrap();
    assert!(func_has_intrinsic(peq_fn, peq_ins, HostIntrinsic::RawToJs));
    assert!(func_has_intrinsic(
        peq_fn,
        peq_ins,
        HostIntrinsic::RawFromJs
    ));
    assert!(!func_has_intrinsic(peq_fn, peq_ins, HostIntrinsic::BoxNew));
    assert!(!func_has_intrinsic(peq_fn, peq_ins, HostIntrinsic::BoxRef));
    let calls_eq_directly = peq_fn.blocks.iter().any(|blk| {
        blk.all_ops().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic: CallSemantic::Ordinary,
                    ..
                } if peq_ins.str(*link_name) == Some("eq_clos")
            )
        })
    });
    assert!(
        calls_eq_directly,
        "PartialEq BoxRef must be rewritten into direct call to eq_clos on &RawFromJs(prev)"
    );

    // Verify Copy struct (`Quote`) + tuple `(Vec<u32>, Vec<u32>)` both elided in the same fn!
    assert!(touched.contains(&JsName::from("comp_copy_tuple")));
    let ct_fn = funcs[&JsName::from("comp_copy_tuple")].as_ref().unwrap();
    let ct_ins = table[&JsName::from("comp_copy_tuple")]
        .jir
        .interns()
        .unwrap();
    assert!(func_has_intrinsic(ct_fn, ct_ins, HostIntrinsic::RawToJs));
    assert!(func_has_intrinsic(ct_fn, ct_ins, HostIntrinsic::RawFromJs));
    assert!(!func_has_intrinsic(ct_fn, ct_ins, HostIntrinsic::BoxNew));
    assert!(!func_has_intrinsic(ct_fn, ct_ins, HostIntrinsic::BoxVal));
    assert!(!func_has_intrinsic(ct_fn, ct_ins, HostIntrinsic::BoxRef));
    let calls_vec_clone = ct_fn.blocks.iter().any(|blk| {
        blk.all_ops().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } if ct_ins.str(*link_name) == Some("vec_u32_clone")
            )
        })
    });
    assert!(
        !calls_vec_clone,
        "both field Vec::clone calls in tuple Aggregate clone must be removed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "fail-closed negative suite for UnsafeCell, DropKind::Own, impure extern Clone, and non-identity x+1 Clone"
)]
fn elide_memo_host_box_clones_fails_closed_on_unsafe_cell_own_drop_and_impure_or_non_identity_clone(
) {
    use mires_object::jir::types::DropKind;

    let run_negative = |kind: &str| -> BTreeSet<JsName> {
        let mut interns = base_interns();
        let plain_js = |id: TypeId, is_indirect: bool, needs_clone: bool| JsFacts {
            is_indirect,
            needs_clone,
            ..JsFacts::plain(id)
        };
        let s_val = interns.intern_str("val");
        let s_name = interns.intern_str("S");
        let ucell_ty = TypeId(260);
        let payload_ty = TypeId(261);
        let ref_payload_ty = TypeId(262);
        let clone_clos_ty = TypeId(263);

        // Transparent `UnsafeCell<u32>` wrapper (transparent over u32, `needs_clone = true`
        // so it is NOT `is_host_handle_like`).
        let mut uc = TypeDescriptor {
            id: ucell_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 260,
                },
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: U32,
                }),
                peeled: U32,
                ..plain_js(U32, false, true)
            },
        };
        uc.js.needs_clone = true;
        interns.intern_type(uc);

        let field_ty = if kind == "unsafe_cell" { ucell_ty } else { U32 };
        let mut pdesc = TypeDescriptor {
            id: payload_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 261,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: field_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(payload_ty, true, true),
        };
        if kind == "own_drop" {
            pdesc.layout.drop = DropKind::Own;
        }
        interns.intern_type(pdesc);

        let mut rp = TypeDescriptor {
            id: ref_payload_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: payload_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(ref_payload_ty, false, false),
        };
        rp.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(rp);

        let clone_clos_def = DefinitionId {
            crate_id: 4,
            local_hash: 263,
        };
        interns.intern_type(TypeDescriptor {
            id: clone_clos_ty,
            name: None,
            kind: TypeKind::Closure {
                def: clone_clos_def,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::zst(),
            js: plain_js(clone_clos_ty, false, false),
        });

        let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
        let log_bytes = interns.intern_bytes(&encode_extern("logger", "bumpCloneCount"));
        let s_slotget = interns.intern_str("mires.host.slotget");
        let s_slotset = interns.intern_str("mires.host.slotset");
        let s_boxnew = interns.intern_str("mires.host.boxnew");
        let s_boxref = interns.intern_str("mires.host.boxref");
        let s_dummy = interns.intern_str("dummy");
        let s_clone_fn = interns.intern_str("payload_clone");

        let clone_fn_id = mk_id(600);
        let clone_clos_id = ItemId {
            definition: clone_clos_def,
            instantiation: clone_clos_ty.0,
        };
        let comp_id = mk_id(601);

        let clone_fn = {
            let mut b = FuncBuilder::new(
                clone_fn_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_payload_ty],
                    result: payload_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let pr = b.param(ref_payload_ty, O);
            if kind == "impure_clone" {
                b.effect(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_id(610),
                            link_name: s_dummy,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Extern(log_bytes)),
                    },
                    O,
                );
            }
            let deref = b.op(e, OpKind::Deref(pr), payload_ty, O);
            let fv = b.op(
                e,
                OpKind::Field {
                    base: deref,
                    variant: None,
                    field: 0,
                },
                field_ty,
                O,
            );
            let out_f = if kind == "non_identity_clone" {
                let one = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    U32,
                    O,
                );
                b.op(
                    e,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: fv,
                        r: one,
                        ty: U32,
                    },
                    U32,
                    O,
                )
            } else {
                fv
            };
            let agg = b.op(
                e,
                OpKind::Aggregate {
                    ty: payload_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![out_f],
                },
                payload_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(agg)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("clone_fn verifies")
        };

        let clone_clos_fn = {
            let mut b = FuncBuilder::new(
                clone_clos_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![clone_clos_ty, ref_payload_ty],
                    result: payload_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _env = b.param(clone_clos_ty, O);
            let pr = b.param(ref_payload_ty, O);
            let out = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: clone_fn_id,
                        link_name: s_clone_fn,
                    },
                    args: vec![pr],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                payload_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(out)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("clone_clos verifies")
        };

        let comp_fn = {
            let mut b = FuncBuilder::new(
                comp_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![BOOL, U32],
                    result: U32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_dirty = b.param(BOOL, O);
            let p_x = b.param(U32, O);
            let n1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let s0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let cache = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(611),
                        link_name: s_dummy,
                    },
                    args: vec![n1],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
                },
                JS_VAL,
                O,
            );
            let miss_bb = b.block();
            let hit_bb = b.block();
            let join_bb = b.block();
            let j_val = b.block_param(join_bb, payload_ty, O);

            b.terminate(
                e,
                RTerm::Switch {
                    scrut: p_dirty,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::bare(miss_bb),
                    }],
                    default: BlockTarget::bare(hit_bb),
                },
            );
            let fval = if kind == "unsafe_cell" {
                b.op(
                    miss_bb,
                    OpKind::Aggregate {
                        ty: ucell_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![p_x],
                    },
                    ucell_ty,
                    O,
                )
            } else {
                p_x
            };
            let val = b.op(
                miss_bb,
                OpKind::Aggregate {
                    ty: payload_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![fval],
                },
                payload_ty,
                O,
            );
            let rv = b.op(
                miss_bb,
                OpKind::BorrowView {
                    root: Root::Value(val),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_payload_ty,
                O,
            );
            let cl = b.op(
                miss_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: clone_fn_id,
                        link_name: s_clone_fn,
                    },
                    args: vec![rv],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                payload_ty,
                O,
            );
            let bx = b.op(
                miss_bb,
                zc_marker(s_boxnew, s_dummy, vec![cl], 612),
                JS_VAL,
                O,
            );
            b.effect(
                miss_bb,
                zc_marker(s_slotset, s_dummy, vec![cache, s0, bx], 613),
                O,
            );
            b.terminate(miss_bb, RTerm::Goto(BlockTarget::new(join_bb, vec![val])));

            let raw = b.op(
                hit_bb,
                zc_marker(s_slotget, s_dummy, vec![cache, s0], 614),
                JS_VAL,
                O,
            );
            let cc = b.op(
                hit_bb,
                OpKind::Aggregate {
                    ty: clone_clos_ty,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                clone_clos_ty,
                O,
            );
            let hit = b.op(
                hit_bb,
                zc_marker(s_boxref, s_dummy, vec![raw, cc], 615),
                payload_ty,
                O,
            );
            b.terminate(hit_bb, RTerm::Goto(BlockTarget::new(join_bb, vec![hit])));

            let out_f = b.op(
                join_bb,
                OpKind::Field {
                    base: j_val,
                    variant: None,
                    field: 0,
                },
                field_ty,
                O,
            );
            let out_u32 = if kind == "unsafe_cell" {
                b.op(
                    join_bb,
                    OpKind::Field {
                        base: out_f,
                        variant: None,
                        field: 0,
                    },
                    U32,
                    O,
                )
            } else {
                out_f
            };
            b.terminate(join_bb, RTerm::Return(Some(out_u32)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("comp verifies")
        };

        let mut table = BTreeMap::new();
        let mut comp_item = mk_item(
            "neg_comp",
            comp_id,
            &interns,
            &["payload_clone", "clone_clos"],
        );
        comp_item.linkage = Linkage::rooted("neg_comp".into());
        table.insert(JsName::from("neg_comp"), comp_item);
        table.insert(
            JsName::from("payload_clone"),
            mk_item("payload_clone", clone_fn_id, &interns, &[]),
        );
        table.insert(
            JsName::from("clone_clos"),
            mk_item("clone_clos", clone_clos_id, &interns, &["payload_clone"]),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("neg_comp"), Ok(comp_fn));
        funcs.insert(JsName::from("payload_clone"), Ok(clone_fn));
        funcs.insert(JsName::from("clone_clos"), Ok(clone_clos_fn));
        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let mut items_idx = ItemIndex::new();
        items_idx.insert(
            clone_clos_id,
            ItemEntry {
                name: "clone_clos".to_owned(),
                params: Some(2),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![clone_clos_ty, ref_payload_ty],
                result: Some(payload_ty),
            },
        );
        let heap = native_heap_plan();
        run_pre_post_repr_zero_copy(&mut table, &mut funcs, &live, &items_idx, &heap)
    };

    // Control: clean struct with identity Clone MUST elide!
    assert!(
        run_negative("clean").contains(&JsName::from("neg_comp")),
        "control fixture with clean Freeze struct + identity Clone must elide"
    );
    // All 4 adversarial cases MUST fail closed!
    assert!(
        run_negative("unsafe_cell").is_empty(),
        "struct containing UnsafeCell transparent wrapper must fail closed"
    );
    assert!(
        run_negative("own_drop").is_empty(),
        "struct with DropKind::Own must fail closed"
    );
    assert!(
        run_negative("impure_clone").is_empty(),
        "impure Clone calling extern JS function must fail closed"
    );
    assert!(
        run_negative("non_identity_clone").is_empty(),
        "pure non-identity Clone (x + 1) must fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "regression fixture for inlined indirect KeyedCache::from_slot using HostIntrinsic::Init inside BoxRef closure"
)]
fn stabilizes_callback_through_inlined_indirect_keyed_cache_from_slot() {
    let run_case = |corrupt_kc_slot: bool| -> (BTreeSet<JsName>, bool) {
        let mut interns = base_interns();
        let plain_js = |id: TypeId| JsFacts::plain(id);
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let clos_def = DefinitionId {
            crate_id: 7,
            local_hash: 701,
        };
        let clos_ty = TypeId(7010);
        let clos_id = ItemId {
            definition: clos_def,
            instantiation: clos_ty.0,
        };
        let outer_id = mk_id(702);
        let cb_clos_def = DefinitionId {
            crate_id: 7,
            local_hash: 703,
        };
        let cb_clos_ty = TypeId(7012);
        let cb_clos_id = ItemId {
            definition: cb_clos_def,
            instantiation: cb_clos_ty.0,
        };
        interns.intern_type(TypeDescriptor {
            id: clos_ty,
            name: None,
            kind: TypeKind::Closure {
                def: clos_def,
                upvars: vec![JS_VAL, JS_VAL],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: plain_js(clos_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: cb_clos_ty,
            name: None,
            kind: TypeKind::Closure {
                def: cb_clos_def,
                upvars: vec![U32, JS_VAL],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: plain_js(cb_clos_ty),
        });

        let s_dummy = interns.intern_str("dummy");
        let s_slotget = interns.intern_str("mires.host.slotget");
        let s_slotset = interns.intern_str("mires.host.slotset");
        let s_boxnew = interns.intern_str("mires.host.boxnew");
        let s_boxref = interns.intern_str("mires.host.boxref");
        let s_stricteq = interns.intern_str("mires.host.stricteq");
        let s_init = interns.intern_str("mires.host.init");
        let s_objlit = interns.intern_str("mires.host.objlit");
        let s_arrlit = interns.intern_str("mires.host.arrlit");
        let s_propget = interns.intern_str("mires.host.propget");
        let s_cb0 = interns.intern_str("mires.host.callback0");
        let s_k_a = interns.intern_str("a");
        let s_k_g = interns.intern_str("g");
        let s_k_onclick = interns.intern_str("onClick");
        let s_div = interns.intern_str("div");
        let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
        let jsx_bytes = interns.intern_bytes(&encode_extern("react/jsx-runtime", "jsx"));

        let cb_clos_fn = {
            let mut b = FuncBuilder::new(
                cb_clos_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![cb_clos_ty],
                    result: UNIT,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _env = b.param(cb_clos_ty, O);
            let u = b.op(e, OpKind::Const(ConstTree::Unit), UNIT, O);
            b.terminate(e, RTerm::Return(Some(u)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("cb_clos verifies")
        };

        let clos_fn = {
            let mut b = FuncBuilder::new(
                clos_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![clos_ty, JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let env = b.param(clos_ty, O);
            let _box_ref_arg = b.param(JS_VAL, O);
            let miss_kc = b.block();
            let hit_kc = b.block();
            let use_kc = b.block();
            let kc_val = b.block_param(use_kc, JS_VAL, O);

            let cache = b.op(
                e,
                OpKind::Field {
                    base: env,
                    variant: None,
                    field: 0,
                },
                JS_VAL,
                O,
            );
            let s2 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 2,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let raw_kc = b.op(
                e,
                zc_marker(s_slotget, s_dummy, vec![cache, s2], 710),
                JS_VAL,
                O,
            );
            let u0 = b.op(e, OpKind::Const(ConstTree::Unit), UNIT, O);
            let sent = b.op(e, zc_marker(s_init, s_dummy, vec![u0], 711), JS_VAL, O);
            let is_sent = b.op(
                e,
                zc_marker(s_stricteq, s_dummy, vec![raw_kc, sent], 712),
                BOOL,
                O,
            );
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: is_sent,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget {
                            block: hit_kc,
                            args: Vec::new(),
                        },
                    }],
                    default: BlockTarget {
                        block: miss_kc,
                        args: Vec::new(),
                    },
                },
            );

            let empty_arr = b.op(
                miss_kc,
                zc_marker(s_arrlit, s_dummy, Vec::new(), 713),
                JS_VAL,
                O,
            );
            let zero = b.op(
                miss_kc,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let kg = b.op(miss_kc, OpKind::Const(ConstTree::Str(s_k_g)), JS_VAL, O);
            let ka = b.op(miss_kc, OpKind::Const(ConstTree::Str(s_k_a)), JS_VAL, O);
            let new_kc = b.op(
                miss_kc,
                zc_marker(s_objlit, s_dummy, vec![kg, zero, ka, empty_arr], 714),
                JS_VAL,
                O,
            );
            b.effect(
                miss_kc,
                zc_marker(s_slotset, s_dummy, vec![cache, s2, new_kc], 715),
                O,
            );
            if corrupt_kc_slot {
                let bad = b.op(
                    miss_kc,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 99,
                        width: IntWidth::W32,
                    }),
                    U32,
                    O,
                );
                b.effect(
                    miss_kc,
                    zc_marker(s_slotset, s_dummy, vec![cache, s2, bad], 716),
                    O,
                );
            }
            b.terminate(
                miss_kc,
                RTerm::Goto(BlockTarget {
                    block: use_kc,
                    args: vec![new_kc],
                }),
            );

            b.terminate(
                hit_kc,
                RTerm::Goto(BlockTarget {
                    block: use_kc,
                    args: vec![raw_kc],
                }),
            );

            let s0 = b.op(
                use_kc,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let s1 = b.op(
                use_kc,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let cb_box = b.op(
                use_kc,
                OpKind::Field {
                    base: env,
                    variant: None,
                    field: 1,
                },
                JS_VAL,
                O,
            );
            let ka2 = b.op(use_kc, OpKind::Const(ConstTree::Str(s_k_a)), JS_VAL, O);
            let kc_arr = b.op(
                use_kc,
                zc_marker(s_propget, s_dummy, vec![kc_val, ka2], 718),
                JS_VAL,
                O,
            );
            let prev_entry = b.op(
                use_kc,
                zc_marker(s_slotget, s_dummy, vec![kc_arr, s0], 719),
                JS_VAL,
                O,
            );
            let retrieved = b.op(
                use_kc,
                zc_marker(s_slotget, s_dummy, vec![prev_entry, s1], 720),
                JS_VAL,
                O,
            );
            let cb_env = b.op(
                use_kc,
                OpKind::Aggregate {
                    ty: cb_clos_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![s0, retrieved],
                },
                cb_clos_ty,
                O,
            );
            let js_fn = b.op(
                use_kc,
                zc_marker(s_cb0, s_dummy, vec![cb_env], 721),
                JS_VAL,
                O,
            );
            let k_oc = b.op(
                use_kc,
                OpKind::Const(ConstTree::Str(s_k_onclick)),
                JS_VAL,
                O,
            );
            let props = b.op(
                use_kc,
                zc_marker(s_objlit, s_dummy, vec![k_oc, js_fn], 722),
                JS_VAL,
                O,
            );
            let tag = b.op(use_kc, OpKind::Const(ConstTree::Str(s_div)), JS_VAL, O);
            let el = b.op(
                use_kc,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(723),
                        link_name: s_dummy,
                    },
                    args: vec![tag, props],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(jsx_bytes)),
                },
                JS_VAL,
                O,
            );
            let new_entry = b.op(
                use_kc,
                zc_marker(s_arrlit, s_dummy, vec![el, cb_box], 732),
                JS_VAL,
                O,
            );
            b.effect(
                use_kc,
                zc_marker(s_slotset, s_dummy, vec![kc_arr, s0, new_entry], 733),
                O,
            );
            b.terminate(use_kc, RTerm::Return(Some(el)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("clos_fn verifies")
        };

        let outer_fn = {
            let mut b = FuncBuilder::new(
                outer_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32, JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let dep = b.param(U32, O);
            let state_box = b.param(JS_VAL, O);
            let dirty_bb = b.block();
            let clean_bb = b.block();
            let join_bb = b.block();
            let cb_j = b.block_param(join_bb, JS_VAL, O);

            let n4 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 4,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let arr = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(724),
                        link_name: s_dummy,
                    },
                    args: vec![n4],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
                },
                JS_VAL,
                O,
            );
            let s0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let s1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let prev_dep = b.op(
                e,
                zc_marker(s_slotget, s_dummy, vec![arr, s0], 725),
                JS_VAL,
                O,
            );
            let eq = b.op(
                e,
                zc_marker(s_stricteq, s_dummy, vec![prev_dep, dep], 726),
                BOOL,
                O,
            );
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: eq,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget {
                            block: dirty_bb,
                            args: Vec::new(),
                        },
                    }],
                    default: BlockTarget {
                        block: clean_bb,
                        args: Vec::new(),
                    },
                },
            );

            b.effect(
                dirty_bb,
                zc_marker(s_slotset, s_dummy, vec![arr, s0, dep], 727),
                O,
            );
            let cb_clos_val = b.op(
                dirty_bb,
                OpKind::Aggregate {
                    ty: CB_CLOSURE,
                    variant: 0,
                    active_field: None,
                    fields: vec![dep],
                },
                CB_CLOSURE,
                O,
            );
            let cb_new = b.op(
                dirty_bb,
                zc_marker(s_boxnew, s_dummy, vec![cb_clos_val], 728),
                JS_VAL,
                O,
            );
            b.effect(
                dirty_bb,
                zc_marker(s_slotset, s_dummy, vec![arr, s1, cb_new], 729),
                O,
            );
            b.terminate(
                dirty_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![cb_new],
                }),
            );

            let cb_old = b.op(
                clean_bb,
                zc_marker(s_slotget, s_dummy, vec![arr, s1], 730),
                JS_VAL,
                O,
            );
            b.terminate(
                clean_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![cb_old],
                }),
            );

            let env = b.op(
                join_bb,
                OpKind::Aggregate {
                    ty: clos_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![arr, cb_j],
                },
                clos_ty,
                O,
            );
            let out = b.op(
                join_bb,
                zc_marker(s_boxref, s_dummy, vec![state_box, env], 731),
                JS_VAL,
                O,
            );
            b.terminate(join_bb, RTerm::Return(Some(out)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("outer_fn verifies")
        };

        let mut table = BTreeMap::new();
        let mut outer_item = mk_item("outer_comp", outer_id, &interns, &["inlined_kc_clos"]);
        outer_item.linkage = Linkage::rooted("outer_comp".into());
        table.insert(JsName::from("outer_comp"), outer_item);
        table.insert(
            JsName::from("inlined_kc_clos"),
            mk_item("inlined_kc_clos", clos_id, &interns, &["cb_clos"]),
        );
        table.insert(
            JsName::from("cb_clos"),
            mk_item("cb_clos", cb_clos_id, &interns, &[]),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("outer_comp"), Ok(outer_fn));
        funcs.insert(JsName::from("inlined_kc_clos"), Ok(clos_fn));
        funcs.insert(JsName::from("cb_clos"), Ok(cb_clos_fn));
        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let mut items_idx = ItemIndex::new();
        items_idx.insert(
            clos_id,
            ItemEntry {
                name: "inlined_kc_clos".to_owned(),
                params: Some(2),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![clos_ty, JS_VAL],
                result: Some(JS_VAL),
            },
        );
        items_idx.insert(
            cb_clos_id,
            ItemEntry {
                name: "cb_clos".to_owned(),
                params: Some(1),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![cb_clos_ty],
                result: Some(UNIT),
            },
        );
        let touched = run(
            &mut table,
            &mut funcs,
            &live,
            &items_idx,
            &native_heap_plan(),
        )
        .touched;
        let has_box_replace = funcs
            .get(&JsName::from("outer_comp"))
            .and_then(|r| r.as_ref().ok())
            .is_some_and(|f| {
                let ins = table[&JsName::from("outer_comp")].jir.interns().unwrap();
                f.blocks.iter().any(|blk| {
                    blk.all_ops().any(|op| {
                        call_host_intrinsic(op, ins) == Some(HostIntrinsic::BoxNew)
                            && matches!(&op.kind, OpKind::Call { args, .. } if args.len() == 2)
                    })
                })
            });
        (touched, has_box_replace)
    };

    let (touched_ok, has_replace_ok) = run_case(false);
    assert!(
        touched_ok.contains(&JsName::from("outer_comp")) && has_replace_ok,
        "inlined indirect KeyedCache::from_slot using HostIntrinsic::Init must allow box_replace stabilization"
    );
    let (_, has_replace_corrupt) = run_case(true);
    assert!(
        !has_replace_corrupt,
        "conflicting non-cache write to indirect KeyedCache slot must fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests Vec::into_iter NonNull transmute + multi-block clone sweep + fail-closed StoreThrough/NativeVecPush"
)]
fn elides_into_iter_nonnull_transmute_and_rejects_mut_ptr_store_or_push() {
    use mires_object::jir::types::DropKind;

    #[derive(Clone, Copy)]
    enum UseKind {
        ReadOnlyIntoIter,
        StoreThroughPtr,
        PushMutVec,
    }
    let run_case = |use_kind: UseKind| -> (BTreeSet<JsName>, Option<Func>, Option<Interns>) {
        let mut interns = base_interns();
        let plain_js = |id: TypeId, is_indirect: bool, needs_clone: bool| JsFacts {
            is_indirect,
            needs_clone,
            ..JsFacts::plain(id)
        };
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let mut_ptr_u32 = TypeId(7101);
        let const_ptr_u32 = TypeId(7102);
        let nonnull_u32 = TypeId(7103);
        let vec_u32 = TypeId(7104);
        let ref_vec_u32 = TypeId(7105);
        let mut_ref_vec_u32 = TypeId(7106);
        let slice_u32 = TypeId(7107);
        let ref_slice_u32 = TypeId(7108);
        let clos_def = DefinitionId {
            crate_id: 7,
            local_hash: 741,
        };
        let clos_ty = TypeId(7109);
        let clos_id = ItemId {
            definition: clos_def,
            instantiation: clos_ty.0,
        };
        let comp_id = mk_id(740);

        let mut mp = TypeDescriptor {
            id: mut_ptr_u32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(mut_ptr_u32, false, false),
        };
        mp.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(mp);

        let mut cp = TypeDescriptor {
            id: const_ptr_u32,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: U32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(const_ptr_u32, false, false),
        };
        cp.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(cp);

        let s_ptr = interns.intern_str("pointer");
        let s_nn = interns.intern_str("NonNull");
        interns.intern_type(TypeDescriptor {
            id: nonnull_u32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 7103,
                },
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_nn,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_ptr),
                        ty: const_ptr_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: const_ptr_u32,
                }),
                peeled: const_ptr_u32,
                shape: JsShape::Pointer(PointerForm::Thin),
                ..plain_js(nonnull_u32, false, false)
            },
        });

        let s_vec = interns.intern_str("Vec");
        let f_buf = interns.intern_str("buf");
        let f_len = interns.intern_str("len");
        let mut v_layout = LayoutFacts::sized(8, nz4);
        v_layout.drop = DropKind::Own;
        let v_meta = StructMeta {
            candidate: StructCandidate::Vec(HeapAllocator::Global),
            ..StructMeta::default()
        };
        interns.intern_type(TypeDescriptor {
            id: vec_u32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 7104,
                },
                args: vec![U32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_buf),
                            ty: mut_ptr_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_len),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                    meta: v_meta,
                },
            },
            layout: v_layout,
            js: plain_js(vec_u32, true, true),
        });

        let mut rv_desc = TypeDescriptor {
            id: ref_vec_u32,
            name: None,
            kind: TypeKind::Reference {
                pointee: vec_u32,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(ref_vec_u32, false, false),
        };
        rv_desc.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(rv_desc);

        let mut mrv_desc = TypeDescriptor {
            id: mut_ref_vec_u32,
            name: None,
            kind: TypeKind::Reference {
                pointee: vec_u32,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(mut_ref_vec_u32, false, false),
        };
        mrv_desc.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(mrv_desc);

        interns.intern_type(TypeDescriptor {
            id: slice_u32,
            name: None,
            kind: TypeKind::Slice(U32),
            layout: LayoutFacts::unsized_layout(0, nz4),
            js: plain_js(slice_u32, true, false),
        });
        let mut rsl_desc = TypeDescriptor {
            id: ref_slice_u32,
            name: None,
            kind: TypeKind::Reference {
                pointee: slice_u32,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: plain_js(ref_slice_u32, false, false),
        };
        rsl_desc.js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(rsl_desc);

        interns.intern_type(TypeDescriptor {
            id: clos_ty,
            name: None,
            kind: TypeKind::Closure {
                def: clos_def,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::zst(),
            js: plain_js(clos_ty, false, false),
        });

        let s_dummy = interns.intern_str("dummy");
        let s_vec_u32_clone = interns.intern_str("vec_u32_clone");
        let s_slotget = interns.intern_str("mires.host.slotget");
        let s_slotset = interns.intern_str("mires.host.slotset");
        let s_boxnew = interns.intern_str("mires.host.boxnew");
        let s_boxref = interns.intern_str("mires.host.boxref");
        let s_copy_no = interns.intern_str("copy_nonoverlapping");
        let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
        let vec_clone_id = mk_id(742);

        let vec_clone_fn = {
            let mut b = FuncBuilder::new(
                vec_clone_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_vec_u32],
                    result: vec_u32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let rv = b.param(ref_vec_u32, O);
            let n = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(755),
                        link_name: s_dummy,
                    },
                    args: vec![rv],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecLen),
                },
                U32,
                O,
            );
            let out = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(756),
                        link_name: s_dummy,
                    },
                    args: vec![n],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
                },
                vec_u32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(out)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("vec_clone_fn verifies")
        };

        let clos_fn = {
            let mut b = FuncBuilder::new(
                clos_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![clos_ty, ref_vec_u32],
                    result: vec_u32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _env = b.param(clos_ty, O);
            let rv = b.param(ref_vec_u32, O);
            let cl = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: vec_clone_id,
                        link_name: s_vec_u32_clone,
                    },
                    args: vec![rv],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                vec_u32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(cl)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("clos_fn verifies")
        };

        let comp_fn = {
            let mut b = FuncBuilder::new(
                comp_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![BOOL, U32],
                    result: U32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let dirty = b.param(BOOL, O);
            let n = b.param(U32, O);
            let miss_bb = b.block();
            let copy_bb = b.block();
            let copy_exec_bb = b.block();
            let p_dst = b.block_param(copy_exec_bb, mut_ptr_u32, O);
            let store_bb = b.block();
            let hit_bb = b.block();
            let join_bb = b.block();
            let j_vec = b.block_param(join_bb, vec_u32, O);

            let n2 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 2,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let cache = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(743),
                        link_name: s_dummy,
                    },
                    args: vec![n2],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
                },
                JS_VAL,
                O,
            );
            let s0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: dirty,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget {
                            block: hit_bb,
                            args: Vec::new(),
                        },
                    }],
                    default: BlockTarget {
                        block: miss_bb,
                        args: Vec::new(),
                    },
                },
            );

            let val = b.op(
                miss_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(744),
                        link_name: s_dummy,
                    },
                    args: vec![n],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
                },
                vec_u32,
                O,
            );
            let val_ref = b.op(
                miss_bb,
                OpKind::BorrowView {
                    root: Root::Value(val),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_vec_u32,
                O,
            );
            let sl = b.op(
                miss_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(745),
                        link_name: s_dummy,
                    },
                    args: vec![val_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
                },
                ref_slice_u32,
                O,
            );
            let sl_len = b.op(
                miss_bb,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: sl,
                    ty: ref_slice_u32,
                },
                U32,
                O,
            );
            let cloned = b.op(
                miss_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(746),
                        link_name: s_dummy,
                    },
                    args: vec![sl_len],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
                },
                vec_u32,
                O,
            );
            let gt0 = b.op(
                miss_bb,
                OpKind::Binary {
                    op: BinaryOp::Gt,
                    l: sl_len,
                    r: s0,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                miss_bb,
                RTerm::Switch {
                    scrut: gt0,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget {
                            block: store_bb,
                            args: Vec::new(),
                        },
                    }],
                    default: BlockTarget {
                        block: copy_bb,
                        args: Vec::new(),
                    },
                },
            );

            let dst_ref = b.op(
                copy_bb,
                OpKind::BorrowView {
                    root: Root::Value(cloned),
                    path: Vec::new(),
                    mutable: true,
                },
                mut_ref_vec_u32,
                O,
            );
            let dst_ptr = b.op(
                copy_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(747),
                        link_name: s_dummy,
                    },
                    args: vec![dst_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
                },
                mut_ptr_u32,
                O,
            );
            b.terminate(
                copy_bb,
                RTerm::Goto(BlockTarget {
                    block: copy_exec_bb,
                    args: vec![dst_ptr],
                }),
            );

            b.effect(
                copy_exec_bb,
                OpKind::Intrinsic {
                    name: s_copy_no,
                    types: vec![U32],
                    fallback: None,
                    args: vec![sl, p_dst, sl_len],
                    track_caller: CallerLocation::None,
                },
                O,
            );
            b.effect(
                copy_exec_bb,
                OpKind::SetField {
                    base: cloned,
                    variant: None,
                    field: 1,
                    v: sl_len,
                },
                O,
            );
            b.terminate(
                copy_exec_bb,
                RTerm::Goto(BlockTarget {
                    block: store_bb,
                    args: Vec::new(),
                }),
            );

            let bx = b.op(
                store_bb,
                zc_marker(s_boxnew, s_dummy, vec![cloned], 748),
                JS_VAL,
                O,
            );
            b.effect(
                store_bb,
                zc_marker(s_slotset, s_dummy, vec![cache, s0, bx], 749),
                O,
            );
            b.terminate(
                store_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![val],
                }),
            );

            let raw = b.op(
                hit_bb,
                zc_marker(s_slotget, s_dummy, vec![cache, s0], 750),
                JS_VAL,
                O,
            );
            let cc = b.op(
                hit_bb,
                OpKind::Aggregate {
                    ty: clos_ty,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                clos_ty,
                O,
            );
            let hit = b.op(
                hit_bb,
                zc_marker(s_boxref, s_dummy, vec![raw, cc], 751),
                vec_u32,
                O,
            );
            b.terminate(
                hit_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![hit],
                }),
            );

            let mv = b.op(
                join_bb,
                OpKind::BorrowView {
                    root: Root::Value(j_vec),
                    path: Vec::new(),
                    mutable: true,
                },
                mut_ref_vec_u32,
                O,
            );
            let ret_v = match use_kind {
                UseKind::PushMutVec => {
                    b.effect(
                        join_bb,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: mk_id(752),
                                link_name: s_dummy,
                            },
                            args: vec![mv, n],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                        },
                        O,
                    );
                    s0
                }
                UseKind::ReadOnlyIntoIter | UseKind::StoreThroughPtr => {
                    let ptr = b.op(
                        join_bb,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: mk_id(753),
                                link_name: s_dummy,
                            },
                            args: vec![mv],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
                        },
                        mut_ptr_u32,
                        O,
                    );
                    let nn = b.op(
                        join_bb,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ptr,
                            from: mut_ptr_u32,
                            to: nonnull_u32,
                        },
                        nonnull_u32,
                        O,
                    );
                    let ptr2 = b.op(
                        join_bb,
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: nn,
                            from: nonnull_u32,
                            to: mut_ptr_u32,
                        },
                        mut_ptr_u32,
                        O,
                    );
                    if matches!(use_kind, UseKind::StoreThroughPtr) {
                        b.effect(join_bb, OpKind::StoreThrough { ptr: ptr2, v: n }, O);
                    }
                    b.op(join_bb, OpKind::Deref(ptr2), U32, O)
                }
            };
            b.terminate(join_bb, RTerm::Return(Some(ret_v)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("comp_fn verifies")
        };

        let mut table = BTreeMap::new();
        let mut comp_item = mk_item("into_iter_comp", comp_id, &interns, &["vec_clone_clos"]);
        comp_item.linkage = Linkage::rooted("into_iter_comp".into());
        table.insert(JsName::from("into_iter_comp"), comp_item);
        table.insert(
            JsName::from("vec_clone_clos"),
            mk_item("vec_clone_clos", clos_id, &interns, &["vec_u32_clone"]),
        );
        table.insert(
            JsName::from("vec_u32_clone"),
            mk_item("vec_u32_clone", vec_clone_id, &interns, &[]),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("into_iter_comp"), Ok(comp_fn));
        funcs.insert(JsName::from("vec_clone_clos"), Ok(clos_fn));
        funcs.insert(JsName::from("vec_u32_clone"), Ok(vec_clone_fn));
        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let mut items_idx = ItemIndex::new();
        items_idx.insert(
            clos_id,
            ItemEntry {
                name: "vec_clone_clos".to_owned(),
                params: Some(2),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![clos_ty, ref_vec_u32],
                result: Some(vec_u32),
            },
        );
        let touched = run_pre_post_repr_zero_copy(
            &mut table,
            &mut funcs,
            &live,
            &items_idx,
            &native_heap_plan(),
        );
        let f = funcs
            .get(&JsName::from("into_iter_comp"))
            .and_then(|r| r.as_ref().ok())
            .map(|vf| vf.as_func().clone());
        let ins = table
            .get(&JsName::from("into_iter_comp"))
            .and_then(|it| it.jir.interns())
            .cloned();
        (touched, f, ins)
    };

    let (touched_ro, opt_f, opt_ins) = run_case(UseKind::ReadOnlyIntoIter);
    assert!(
        touched_ro.contains(&JsName::from("into_iter_comp")),
        "read-only Vec::into_iter (&mut Vec -> NativeVecAsMutPtr -> NonNull transmute -> Deref) must elide"
    );
    let opt_f = opt_f.expect("comp exists");
    let opt_ins = opt_ins.expect("interns exist");
    let mut with_cap_count = 0usize;
    for blk in &opt_f.blocks {
        for op in blk.all_ops() {
            assert!(
                !matches!(
                    call_host_intrinsic(op, &opt_ins),
                    Some(HostIntrinsic::BoxNew | HostIntrinsic::BoxRef)
                ),
                "elided into_iter comp must have zero HostBox ops"
            );
            if matches!(
                &op.kind,
                OpKind::Call {
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
                    ..
                }
            ) {
                with_cap_count += 1;
            }
            assert!(
                !matches!(&op.kind, OpKind::Intrinsic { name, .. } if opt_ins.str(*name) == Some("copy_nonoverlapping")),
                "dead copy_nonoverlapping must be removed"
            );
        }
    }
    assert_eq!(
        with_cap_count, 1,
        "dead clone NativeVecWithCapacity (plus NativeVecAsMutPtr + empty diamond) must be fully swept, leaving only val's allocation"
    );

    let (touched_store, _, _) = run_case(UseKind::StoreThroughPtr);
    assert!(
        touched_store.is_empty(),
        "StoreThrough on NonNull::as_ptr from NativeVecAsMutPtr must fail closed"
    );
    let (touched_push, _, _) = run_case(UseKind::PushMutVec);
    assert!(
        touched_push.is_empty(),
        "NativeVecPush on &mut Vec borrow must fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests HostHandle memo slot with pure PropGet, dead inlined closure reachability, and mutating-caller rejection"
)]
fn elides_pure_host_handle_slot_ignoring_dead_closure_caller_and_rejects_mutating_caller() {
    let run_case = |caller_mutates_host: bool| -> BTreeSet<JsName> {
        let mut interns = base_interns();
        let plain_js = |id: TypeId| JsFacts::plain(id);
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let eval_id = mk_id(760);
        let pure_miss_id = mk_id(761);
        let comp_id = mk_id(762);
        let dead_clos_def = DefinitionId {
            crate_id: 7,
            local_hash: 763,
        };
        let dead_clos_ty = TypeId(7201);
        let dead_clos_id = ItemId {
            definition: dead_clos_def,
            instantiation: dead_clos_ty.0,
        };
        let map_wrapper_ty = TypeId(7202);
        let handle_ty = TypeId(7203);

        let s_handle = interns.intern_str("Instrument");
        let s_raw = interns.intern_str("raw");
        let s_map = interns.intern_str("MapWrapper");
        let s_x = interns.intern_str("x");
        let s_f = interns.intern_str("f");

        interns.intern_type(TypeDescriptor {
            id: handle_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 7203,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_handle,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_raw),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: U32,
                }),
                peeled: U32,
                ..plain_js(handle_ty)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: dead_clos_ty,
            name: None,
            kind: TypeKind::Closure {
                def: dead_clos_def,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::zst(),
            js: plain_js(dead_clos_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: map_wrapper_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 7202,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_map,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_x),
                            ty: U32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f),
                            ty: dead_clos_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(map_wrapper_ty),
        });

        let s_dummy = interns.intern_str("dummy");
        let s_eval = interns.intern_str("eval_handle");
        let s_pure_miss = interns.intern_str("pure_miss");
        let s_slotget = interns.intern_str("mires.host.slotget");
        let s_slotset = interns.intern_str("mires.host.slotset");
        let s_boxnew = interns.intern_str("mires.host.boxnew");
        let s_boxval = interns.intern_str("mires.host.boxval");
        let s_stricteq = interns.intern_str("mires.host.stricteq");
        let s_propget = interns.intern_str("mires.host.propget");
        let s_propset = interns.intern_str("mires.host.propset");
        let s_k_price = interns.intern_str("price");
        let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));

        let pure_miss_fn = {
            let mut b = FuncBuilder::new(
                pure_miss_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![handle_ty],
                    result: handle_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let h = b.param(handle_ty, O);
            b.terminate(e, RTerm::Return(Some(h)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("pure_miss verifies")
        };

        let eval_fn = {
            let mut b = FuncBuilder::new(
                eval_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 4,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL, U32, BOOL, handle_ty],
                    result: handle_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let cache = b.param(JS_VAL, O);
            let slot = b.param(U32, O);
            let dirty = b.param(BOOL, O);
            let raw_h = b.param(handle_ty, O);
            let miss_bb = b.block();
            let hit_bb = b.block();
            let join_bb = b.block();
            let j_h = b.block_param(join_bb, handle_ty, O);

            b.terminate(
                e,
                RTerm::Switch {
                    scrut: dirty,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget {
                            block: hit_bb,
                            args: Vec::new(),
                        },
                    }],
                    default: BlockTarget {
                        block: miss_bb,
                        args: Vec::new(),
                    },
                },
            );
            let produced = b.op(
                miss_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: pure_miss_id,
                        link_name: s_pure_miss,
                    },
                    args: vec![raw_h],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                handle_ty,
                O,
            );
            let bx = b.op(
                miss_bb,
                zc_marker(s_boxnew, s_dummy, vec![produced], 764),
                JS_VAL,
                O,
            );
            b.effect(
                miss_bb,
                zc_marker(s_slotset, s_dummy, vec![cache, slot, bx], 765),
                O,
            );
            b.terminate(
                miss_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![produced],
                }),
            );

            let raw = b.op(
                hit_bb,
                zc_marker(s_slotget, s_dummy, vec![cache, slot], 766),
                JS_VAL,
                O,
            );
            let loaded = b.op(
                hit_bb,
                zc_marker(s_boxval, s_dummy, vec![raw], 767),
                handle_ty,
                O,
            );
            b.terminate(
                hit_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![loaded],
                }),
            );
            b.terminate(join_bb, RTerm::Return(Some(j_h)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("eval_fn verifies")
        };

        let dead_clos_fn = {
            let mut b = FuncBuilder::new(
                dead_clos_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 3,
                        ..AbiSignature::default()
                    },
                    arguments: vec![dead_clos_ty, JS_VAL, handle_ty],
                    result: handle_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _env = b.param(dead_clos_ty, O);
            let bad_cache = b.param(JS_VAL, O);
            let h = b.param(handle_ty, O);
            let s1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let tru = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                BOOL,
                O,
            );
            let r = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: eval_id,
                        link_name: s_eval,
                    },
                    args: vec![bad_cache, s1, tru, h],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                handle_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(r)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("dead_clos verifies")
        };

        let comp_fn = {
            let mut b = FuncBuilder::new(
                comp_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![BOOL, handle_ty],
                    result: U32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let dirty = b.param(BOOL, O);
            let h = b.param(handle_ty, O);
            let n4 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 4,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let cache = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(768),
                        link_name: s_dummy,
                    },
                    args: vec![n4],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
                },
                JS_VAL,
                O,
            );
            let s1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let s2 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 2,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let k_price = b.op(e, OpKind::Const(ConstTree::Str(s_k_price)), JS_VAL, O);
            if caller_mutates_host {
                b.effect(
                    e,
                    zc_marker(s_propset, s_dummy, vec![h, k_price, s1], 769),
                    O,
                );
            }
            let dc_val = b.op(
                e,
                OpKind::Aggregate {
                    ty: dead_clos_ty,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                dead_clos_ty,
                O,
            );
            let _unused_map = b.op(
                e,
                OpKind::Aggregate {
                    ty: map_wrapper_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![s1, dc_val],
                },
                map_wrapper_ty,
                O,
            );
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: eval_id,
                        link_name: s_eval,
                    },
                    args: vec![cache, s1, dirty, h],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                handle_ty,
                O,
            );
            let raw1 = b.op(
                e,
                zc_marker(s_slotget, s_dummy, vec![cache, s1], 770),
                JS_VAL,
                O,
            );
            let raw2 = b.op(
                e,
                zc_marker(s_slotget, s_dummy, vec![cache, s2], 771),
                JS_VAL,
                O,
            );
            let _eq = b.op(
                e,
                zc_marker(s_stricteq, s_dummy, vec![raw1, raw2], 772),
                BOOL,
                O,
            );
            b.effect(
                e,
                zc_marker(s_slotset, s_dummy, vec![cache, s2, raw1], 773),
                O,
            );
            let price = b.op(
                e,
                zc_marker(s_propget, s_dummy, vec![res, k_price], 774),
                U32,
                O,
            );
            b.terminate(e, RTerm::Return(Some(price)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("comp_fn verifies")
        };

        let mut table = BTreeMap::new();
        let mut comp_item = mk_item("handle_comp", comp_id, &interns, &["eval_handle"]);
        comp_item.linkage = Linkage::rooted("handle_comp".into());
        table.insert(JsName::from("handle_comp"), comp_item);
        table.insert(
            JsName::from("eval_handle"),
            mk_item("eval_handle", eval_id, &interns, &["pure_miss"]),
        );
        table.insert(
            JsName::from("pure_miss"),
            mk_item("pure_miss", pure_miss_id, &interns, &[]),
        );
        table.insert(
            JsName::from("dead_clos"),
            mk_item("dead_clos", dead_clos_id, &interns, &["eval_handle"]),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("handle_comp"), Ok(comp_fn));
        funcs.insert(JsName::from("eval_handle"), Ok(eval_fn));
        funcs.insert(JsName::from("pure_miss"), Ok(pure_miss_fn));
        funcs.insert(JsName::from("dead_clos"), Ok(dead_clos_fn));
        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let mut items_idx = ItemIndex::new();
        items_idx.insert(
            dead_clos_id,
            ItemEntry {
                name: "dead_clos".to_owned(),
                params: Some(3),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![dead_clos_ty, JS_VAL, handle_ty],
                result: Some(handle_ty),
            },
        );
        run_pre_post_repr_zero_copy(
            &mut table,
            &mut funcs,
            &live,
            &items_idx,
            &native_heap_plan(),
        )
    };

    assert!(
        run_case(false).contains(&JsName::from("eval_handle")),
        "pure HostHandle memo slot with read-only PropGet and immutable caller must elide (ignoring dead inlined closure)"
    );
    assert!(
        run_case(true).is_empty(),
        "HostHandle memo slot with sentinel dep eq must fail closed when caller mutates host object via PropSet"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Pass 5.4 HostBox clone elision through Callback0/CallbackMut closures for both standalone and inlined patch helpers"
)]
fn elides_memo_host_box_clones_through_js_callback_captured_cache() {
    #[derive(Clone, Copy)]
    enum Mode {
        StandaloneHelperCallback0,
        InlinedPatchCallbackMut,
    }

    let run_case = |mode: Mode| -> (BTreeSet<JsName>, Func, Interns) {
        let mut interns = base_interns();
        let plain_js = |id: TypeId, is_indirect: bool, needs_clone: bool| JsFacts {
            is_indirect,
            needs_clone,
            ..JsFacts::plain(id)
        };
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let s_name = interns.intern_str("DecodedProps");
        let s_val = interns.intern_str("val");
        let payload_ty = TypeId(7301);
        let ref_payload_ty = TypeId(7302);
        let clone_clos_ty = TypeId(7303);
        let patch_clos_ty = TypeId(7304);
        let ref_patch_clos_ty = TypeId(7305);

        interns.intern_type(TypeDescriptor {
            id: payload_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 7301,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(payload_ty, true, true),
        });
        let mut rp = TypeDescriptor {
            id: ref_payload_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: payload_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(ref_payload_ty, false, false),
        };
        rp.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(rp);

        let clone_clos_def = DefinitionId {
            crate_id: 7,
            local_hash: 7303,
        };
        let clone_clos_id = ItemId {
            definition: clone_clos_def,
            instantiation: clone_clos_ty.0,
        };
        interns.intern_type(TypeDescriptor {
            id: clone_clos_ty,
            name: None,
            kind: TypeKind::Closure {
                def: clone_clos_def,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::zst(),
            js: plain_js(clone_clos_ty, false, false),
        });

        let patch_clos_def = DefinitionId {
            crate_id: 7,
            local_hash: 7304,
        };
        let patch_clos_id = ItemId {
            definition: patch_clos_def,
            instantiation: patch_clos_ty.0,
        };
        interns.intern_type(TypeDescriptor {
            id: patch_clos_ty,
            name: None,
            kind: TypeKind::Closure {
                def: patch_clos_def,
                upvars: vec![U32, JS_VAL],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: plain_js(patch_clos_ty, true, false),
        });
        let mut rpc = TypeDescriptor {
            id: ref_patch_clos_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: patch_clos_ty,
                mutable: matches!(mode, Mode::InlinedPatchCallbackMut),
            },
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(ref_patch_clos_ty, false, false),
        };
        rpc.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(rpc);

        let s_dummy = interns.intern_str("dummy");
        let s_slotget = interns.intern_str("mires.host.slotget");
        let s_slotset = interns.intern_str("mires.host.slotset");
        let s_boxnew = interns.intern_str("mires.host.boxnew");
        let s_boxref = interns.intern_str("mires.host.boxref");
        let s_cb0 = interns.intern_str("mires.host.callback0");
        let s_cbmut = interns.intern_str("mires.host.callbackmut");
        let s_clone_fn = interns.intern_str("decoded_clone");
        let s_eval_fn = interns.intern_str("decode_cached");
        let s_patch_fn = interns.intern_str("patch_body");
        let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
        let eff_bytes = interns.intern_bytes(&encode_extern("react", "useLayoutEffect"));
        let sink_bytes = interns.intern_bytes(&encode_extern("dom", "setText"));

        let clone_fn_id = mk_id(780);
        let eval_fn_id = mk_id(781);
        let patch_fn_id = mk_id(782);
        let comp_fn_id = mk_id(783);

        let clone_fn = {
            let mut b = FuncBuilder::new(
                clone_fn_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_payload_ty],
                    result: payload_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let pr = b.param(ref_payload_ty, O);
            let d = b.op(e, OpKind::Deref(pr), payload_ty, O);
            let fv = b.op(
                e,
                OpKind::Field {
                    base: d,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            let agg = b.op(
                e,
                OpKind::Aggregate {
                    ty: payload_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![fv],
                },
                payload_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(agg)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("clone_fn verifies")
        };

        let clone_clos_fn = {
            let mut b = FuncBuilder::new(
                clone_clos_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![clone_clos_ty, ref_payload_ty],
                    result: payload_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _env = b.param(clone_clos_ty, O);
            let pr = b.param(ref_payload_ty, O);
            let out = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: clone_fn_id,
                        link_name: s_clone_fn,
                    },
                    args: vec![pr],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                payload_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(out)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("clone_clos verifies")
        };

        let eval_fn = {
            let mut b = FuncBuilder::new(
                eval_fn_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 4,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL, U32, BOOL, U32],
                    result: payload_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let cache = b.param(JS_VAL, O);
            let slot = b.param(U32, O);
            let dirty = b.param(BOOL, O);
            let raw_x = b.param(U32, O);
            let miss_bb = b.block();
            let hit_bb = b.block();
            let join_bb = b.block();
            let j_val = b.block_param(join_bb, payload_ty, O);

            b.terminate(
                e,
                RTerm::Switch {
                    scrut: dirty,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::bare(miss_bb),
                    }],
                    default: BlockTarget::bare(hit_bb),
                },
            );
            let produced = b.op(
                miss_bb,
                OpKind::Aggregate {
                    ty: payload_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![raw_x],
                },
                payload_ty,
                O,
            );
            let r_prod = b.op(
                miss_bb,
                OpKind::BorrowView {
                    root: Root::Value(produced),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_payload_ty,
                O,
            );
            let cloned = b.op(
                miss_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: clone_fn_id,
                        link_name: s_clone_fn,
                    },
                    args: vec![r_prod],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                payload_ty,
                O,
            );
            let bx = b.op(
                miss_bb,
                zc_marker(s_boxnew, s_dummy, vec![cloned], 784),
                JS_VAL,
                O,
            );
            b.effect(
                miss_bb,
                zc_marker(s_slotset, s_dummy, vec![cache, slot, bx], 785),
                O,
            );
            b.terminate(
                miss_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![produced],
                }),
            );

            let raw = b.op(
                hit_bb,
                zc_marker(s_slotget, s_dummy, vec![cache, slot], 786),
                JS_VAL,
                O,
            );
            let cc = b.op(
                hit_bb,
                OpKind::Aggregate {
                    ty: clone_clos_ty,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                clone_clos_ty,
                O,
            );
            let loaded = b.op(
                hit_bb,
                zc_marker(s_boxref, s_dummy, vec![raw, cc], 787),
                payload_ty,
                O,
            );
            b.terminate(
                hit_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![loaded],
                }),
            );
            b.terminate(join_bb, RTerm::Return(Some(j_val)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("eval_fn verifies")
        };

        let patch_fn = {
            let mut b = FuncBuilder::new(
                patch_fn_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32, JS_VAL],
                    result: UNIT,
                },
            );
            let e = FuncBuilder::ENTRY;
            let ctrl = b.param(U32, O);
            let cache = b.param(JS_VAL, O);
            let s0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let dirty = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Ne,
                    l: ctrl,
                    r: s0,
                    ty: U32,
                },
                BOOL,
                O,
            );
            if matches!(mode, Mode::StandaloneHelperCallback0) {
                let decoded = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: eval_fn_id,
                            link_name: s_eval_fn,
                        },
                        args: vec![cache, s0, dirty, ctrl],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    payload_ty,
                    O,
                );
                let val_u32 = b.op(
                    e,
                    OpKind::Field {
                        base: decoded,
                        variant: None,
                        field: 0,
                    },
                    U32,
                    O,
                );
                b.effect(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_id(792),
                            link_name: s_dummy,
                        },
                        args: vec![val_u32],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Extern(sink_bytes)),
                    },
                    O,
                );
                let u = b.op(e, OpKind::Const(ConstTree::Unit), UNIT, O);
                b.terminate(e, RTerm::Return(Some(u)));
            } else {
                let miss_bb = b.block();
                let hit_bb = b.block();
                let join_bb = b.block();
                let j_val = b.block_param(join_bb, payload_ty, O);
                b.terminate(
                    e,
                    RTerm::Switch {
                        scrut: dirty,
                        scrut_ty: BOOL,
                        cases: vec![SwitchCase {
                            value: 1,
                            target: BlockTarget::bare(miss_bb),
                        }],
                        default: BlockTarget::bare(hit_bb),
                    },
                );
                let produced = b.op(
                    miss_bb,
                    OpKind::Aggregate {
                        ty: payload_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ctrl],
                    },
                    payload_ty,
                    O,
                );
                let r_prod = b.op(
                    miss_bb,
                    OpKind::BorrowView {
                        root: Root::Value(produced),
                        path: Vec::new(),
                        mutable: false,
                    },
                    ref_payload_ty,
                    O,
                );
                let cloned = b.op(
                    miss_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: clone_fn_id,
                            link_name: s_clone_fn,
                        },
                        args: vec![r_prod],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    payload_ty,
                    O,
                );
                let bx = b.op(
                    miss_bb,
                    zc_marker(s_boxnew, s_dummy, vec![cloned], 788),
                    JS_VAL,
                    O,
                );
                b.effect(
                    miss_bb,
                    zc_marker(s_slotset, s_dummy, vec![cache, s0, bx], 789),
                    O,
                );
                b.terminate(
                    miss_bb,
                    RTerm::Goto(BlockTarget {
                        block: join_bb,
                        args: vec![produced],
                    }),
                );

                let raw = b.op(
                    hit_bb,
                    zc_marker(s_slotget, s_dummy, vec![cache, s0], 790),
                    JS_VAL,
                    O,
                );
                let cc = b.op(
                    hit_bb,
                    OpKind::Aggregate {
                        ty: clone_clos_ty,
                        variant: 0,
                        active_field: None,
                        fields: Vec::new(),
                    },
                    clone_clos_ty,
                    O,
                );
                let loaded = b.op(
                    hit_bb,
                    zc_marker(s_boxref, s_dummy, vec![raw, cc], 791),
                    payload_ty,
                    O,
                );
                b.terminate(
                    hit_bb,
                    RTerm::Goto(BlockTarget {
                        block: join_bb,
                        args: vec![loaded],
                    }),
                );
                let val_u32 = b.op(
                    join_bb,
                    OpKind::Field {
                        base: j_val,
                        variant: None,
                        field: 0,
                    },
                    U32,
                    O,
                );
                b.effect(
                    join_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_id(792),
                            link_name: s_dummy,
                        },
                        args: vec![val_u32],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Extern(sink_bytes)),
                    },
                    O,
                );
                let u = b.op(join_bb, OpKind::Const(ConstTree::Unit), UNIT, O);
                b.terminate(join_bb, RTerm::Return(Some(u)));
            }
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("patch_fn verifies")
        };

        let patch_clos_fn = {
            let mut b = FuncBuilder::new(
                patch_clos_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_patch_clos_ty],
                    result: UNIT,
                },
            );
            let e = FuncBuilder::ENTRY;
            let env_ref = b.param(ref_patch_clos_ty, O);
            let env_val = b.op(e, OpKind::Deref(env_ref), patch_clos_ty, O);
            let ctrl = b.op(
                e,
                OpKind::Field {
                    base: env_val,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            if matches!(mode, Mode::InlinedPatchCallbackMut) {
                let one = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    U32,
                    O,
                );
                let next_ctrl = b.op(
                    e,
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: ctrl,
                        r: one,
                        ty: U32,
                    },
                    U32,
                    O,
                );
                b.effect(
                    e,
                    OpKind::SetField {
                        base: env_val,
                        variant: None,
                        field: 0,
                        v: next_ctrl,
                    },
                    O,
                );
            }
            let cache_ref = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(env_ref),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: JS_VAL,
                        },
                    ],
                    mutable: false,
                },
                JS_VAL,
                O,
            );
            let cache = b.op(e, OpKind::Deref(cache_ref), JS_VAL, O);
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: patch_fn_id,
                        link_name: s_patch_fn,
                    },
                    args: vec![ctrl, cache],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let u = b.op(e, OpKind::Const(ConstTree::Unit), UNIT, O);
            b.terminate(e, RTerm::Return(Some(u)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("patch_clos verifies")
        };

        let comp_fn = {
            let mut b = FuncBuilder::new(
                comp_fn_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32],
                    result: UNIT,
                },
            );
            let e = FuncBuilder::ENTRY;
            let ctrl = b.param(U32, O);
            let n4 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 4,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let cache = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(793),
                        link_name: s_dummy,
                    },
                    args: vec![n4],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
                },
                JS_VAL,
                O,
            );
            let env = b.op(
                e,
                OpKind::Aggregate {
                    ty: patch_clos_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ctrl, cache],
                },
                patch_clos_ty,
                O,
            );
            let cb_sec = match mode {
                Mode::StandaloneHelperCallback0 => s_cb0,
                Mode::InlinedPatchCallbackMut => s_cbmut,
            };
            let cb = b.op(e, zc_marker(cb_sec, s_dummy, vec![env], 794), JS_VAL, O);
            // The JS function handle itself escapes to `useLayoutEffect`, while the captured
            // `MemoCache` remains lexically private to `patch_clos`.
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(795),
                        link_name: s_dummy,
                    },
                    args: vec![cb],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(eff_bytes)),
                },
                O,
            );
            let u = b.op(e, OpKind::Const(ConstTree::Unit), UNIT, O);
            b.terminate(e, RTerm::Return(Some(u)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("comp_fn verifies")
        };

        let mut table = BTreeMap::new();
        let mut comp_item = mk_item("island_comp", comp_fn_id, &interns, &["patch_clos"]);
        comp_item.linkage = Linkage::rooted("island_comp".into());
        table.insert(JsName::from("island_comp"), comp_item);
        table.insert(
            JsName::from("patch_clos"),
            mk_item("patch_clos", patch_clos_id, &interns, &["patch_body"]),
        );
        table.insert(
            JsName::from("patch_body"),
            mk_item(
                "patch_body",
                patch_fn_id,
                &interns,
                &["decode_cached", "decoded_clone", "clone_clos"],
            ),
        );
        table.insert(
            JsName::from("decode_cached"),
            mk_item(
                "decode_cached",
                eval_fn_id,
                &interns,
                &["decoded_clone", "clone_clos"],
            ),
        );
        table.insert(
            JsName::from("decoded_clone"),
            mk_item("decoded_clone", clone_fn_id, &interns, &[]),
        );
        table.insert(
            JsName::from("clone_clos"),
            mk_item("clone_clos", clone_clos_id, &interns, &["decoded_clone"]),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("island_comp"), Ok(comp_fn));
        funcs.insert(JsName::from("patch_clos"), Ok(patch_clos_fn));
        funcs.insert(JsName::from("patch_body"), Ok(patch_fn));
        if matches!(mode, Mode::StandaloneHelperCallback0) {
            funcs.insert(JsName::from("decode_cached"), Ok(eval_fn));
        }
        funcs.insert(JsName::from("decoded_clone"), Ok(clone_fn));
        funcs.insert(JsName::from("clone_clos"), Ok(clone_clos_fn));

        let live: BTreeSet<JsName> = funcs.keys().cloned().collect();
        let mut items_idx = ItemIndex::new();
        items_idx.insert(
            patch_clos_id,
            ItemEntry {
                name: "patch_clos".to_owned(),
                params: Some(1),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![ref_patch_clos_ty],
                result: Some(UNIT),
            },
        );
        items_idx.insert(
            clone_clos_id,
            ItemEntry {
                name: "clone_clos".to_owned(),
                params: Some(2),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![clone_clos_ty, ref_payload_ty],
                result: Some(payload_ty),
            },
        );
        let touched = elide_memo_host_box_clones(
            &mut table,
            &mut funcs,
            &live,
            &items_idx,
            &native_heap_plan(),
        );
        let target_name = match mode {
            Mode::StandaloneHelperCallback0 => JsName::from("decode_cached"),
            Mode::InlinedPatchCallbackMut => JsName::from("patch_body"),
        };
        let out_fn = funcs[&target_name].as_ref().unwrap().as_func().clone();
        let out_ins = table[&target_name].jir.interns().unwrap().clone();
        (touched, out_fn, out_ins)
    };

    let assert_zero_copy = |label: &str,
                            expected_fn: &str,
                            touched: &BTreeSet<JsName>,
                            f: &Func,
                            ins: &Interns| {
        assert!(
            touched.contains(&JsName::from(expected_fn)),
            "{label}: expected `{expected_fn}` to be rewritten, touched={touched:?}"
        );
        let mut saw_raw_to = false;
        let mut saw_raw_from = false;
        let mut saw_box = false;
        for blk in &f.blocks {
            for op in blk.all_ops() {
                match call_host_intrinsic(op, ins) {
                    Some(HostIntrinsic::RawToJs) => saw_raw_to = true,
                    Some(HostIntrinsic::RawFromJs) => saw_raw_from = true,
                    Some(HostIntrinsic::BoxNew | HostIntrinsic::BoxRef) => saw_box = true,
                    _ => {}
                }
            }
        }
        assert!(
            saw_raw_to && saw_raw_from && !saw_box,
            "{label}: expected RawToJs+RawFromJs and zero BoxNew/BoxRef (raw_to={saw_raw_to}, raw_from={saw_raw_from}, box={saw_box})"
        );
    };

    let (t1, f1, i1) = run_case(Mode::StandaloneHelperCallback0);
    assert_zero_copy(
        "Callback0 + standalone helper",
        "decode_cached",
        &t1,
        &f1,
        &i1,
    );
    let (t2, f2, i2) = run_case(Mode::InlinedPatchCallbackMut);
    assert_zero_copy("CallbackMut + inlined patch", "patch_body", &t2, &f2, &i2);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "fail-closed negative suite for JS callback closure capture tracking (escape, return, export, address-taken, non-private site, drop glue, returned cached value)"
)]
fn elide_memo_host_box_clones_fails_closed_on_unsafe_js_callback_capture() {
    use mires_object::jir::types::DropKind;

    let run_negative = |kind: &str| -> BTreeSet<JsName> {
        let mut interns = base_interns();
        let plain_js = |id: TypeId, is_indirect: bool, needs_clone: bool| JsFacts {
            is_indirect,
            needs_clone,
            ..JsFacts::plain(id)
        };
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let s_name = interns.intern_str("DecodedProps");
        let s_val = interns.intern_str("val");
        let payload_ty = TypeId(7401);
        let ref_payload_ty = TypeId(7402);
        let clone_clos_ty = TypeId(7403);
        let patch_clos_ty = TypeId(7404);
        let ref_patch_clos_ty = TypeId(7405);

        interns.intern_type(TypeDescriptor {
            id: payload_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 7401,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(payload_ty, true, true),
        });
        let mut rp = TypeDescriptor {
            id: ref_payload_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: payload_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(ref_payload_ty, false, false),
        };
        rp.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(rp);

        let clone_clos_def = DefinitionId {
            crate_id: 7,
            local_hash: 7403,
        };
        let clone_clos_id = ItemId {
            definition: clone_clos_def,
            instantiation: clone_clos_ty.0,
        };
        interns.intern_type(TypeDescriptor {
            id: clone_clos_ty,
            name: None,
            kind: TypeKind::Closure {
                def: clone_clos_def,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::zst(),
            js: plain_js(clone_clos_ty, false, false),
        });

        let patch_clos_def = DefinitionId {
            crate_id: 7,
            local_hash: 7404,
        };
        let patch_clos_id = ItemId {
            definition: patch_clos_def,
            instantiation: patch_clos_ty.0,
        };
        let mut clos_layout = LayoutFacts::sized(8, nz4);
        if kind == "callback_once_needs_drop" {
            clos_layout.drop = DropKind::Own;
        }
        interns.intern_type(TypeDescriptor {
            id: patch_clos_ty,
            name: None,
            kind: TypeKind::Closure {
                def: patch_clos_def,
                upvars: vec![U32, JS_VAL],
                fn_pointer_shim: None,
            },
            layout: clos_layout,
            js: plain_js(patch_clos_ty, true, false),
        });
        let mut rpc = TypeDescriptor {
            id: ref_patch_clos_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: patch_clos_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(ref_patch_clos_ty, false, false),
        };
        rpc.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(rpc);

        let s_dummy = interns.intern_str("dummy");
        let s_slotget = interns.intern_str("mires.host.slotget");
        let s_slotset = interns.intern_str("mires.host.slotset");
        let s_boxnew = interns.intern_str("mires.host.boxnew");
        let s_boxref = interns.intern_str("mires.host.boxref");
        let s_cb0 = interns.intern_str("mires.host.callback0");
        let s_cbonce = interns.intern_str("mires.host.callbackonce");
        let s_clone_fn = interns.intern_str("neg_clone");
        let s_patch_clos = interns.intern_str("neg_patch_clos");
        let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
        let leak_bytes = interns.intern_bytes(&encode_extern("external", "leak"));

        let clone_fn_id = mk_id(800);
        let comp_fn_id = mk_id(801);
        let bad_comp_id = mk_id(802);

        let clone_fn = {
            let mut b = FuncBuilder::new(
                clone_fn_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_payload_ty],
                    result: payload_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let pr = b.param(ref_payload_ty, O);
            let d = b.op(e, OpKind::Deref(pr), payload_ty, O);
            let fv = b.op(
                e,
                OpKind::Field {
                    base: d,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            let agg = b.op(
                e,
                OpKind::Aggregate {
                    ty: payload_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![fv],
                },
                payload_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(agg)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("clone_fn verifies")
        };

        let clone_clos_fn = {
            let mut b = FuncBuilder::new(
                clone_clos_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![clone_clos_ty, ref_payload_ty],
                    result: payload_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _env = b.param(clone_clos_ty, O);
            let pr = b.param(ref_payload_ty, O);
            let out = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: clone_fn_id,
                        link_name: s_clone_fn,
                    },
                    args: vec![pr],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                payload_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(out)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("clone_clos verifies")
        };

        let clos_ret_ty = match kind {
            "closure_returns_cache" => JS_VAL,
            "closure_returns_cached_value" => payload_ty,
            _ => UNIT,
        };
        let patch_clos_fn = {
            let mut b = FuncBuilder::new(
                patch_clos_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_patch_clos_ty],
                    result: clos_ret_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let env_ref = b.param(ref_patch_clos_ty, O);
            let env_val = b.op(e, OpKind::Deref(env_ref), patch_clos_ty, O);
            let ctrl = b.op(
                e,
                OpKind::Field {
                    base: env_val,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            let cache = b.op(
                e,
                OpKind::Field {
                    base: env_val,
                    variant: None,
                    field: 1,
                },
                JS_VAL,
                O,
            );
            if kind == "cache_escapes_in_closure" {
                b.effect(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_id(803),
                            link_name: s_dummy,
                        },
                        args: vec![cache],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Extern(leak_bytes)),
                    },
                    O,
                );
            }
            let s0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let dirty = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Ne,
                    l: ctrl,
                    r: s0,
                    ty: U32,
                },
                BOOL,
                O,
            );
            let miss_bb = b.block();
            let hit_bb = b.block();
            let join_bb = b.block();
            let j_val = b.block_param(join_bb, payload_ty, O);

            b.terminate(
                e,
                RTerm::Switch {
                    scrut: dirty,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::bare(miss_bb),
                    }],
                    default: BlockTarget::bare(hit_bb),
                },
            );
            let produced = b.op(
                miss_bb,
                OpKind::Aggregate {
                    ty: payload_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ctrl],
                },
                payload_ty,
                O,
            );
            let r_prod = b.op(
                miss_bb,
                OpKind::BorrowView {
                    root: Root::Value(produced),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_payload_ty,
                O,
            );
            let cloned = b.op(
                miss_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: clone_fn_id,
                        link_name: s_clone_fn,
                    },
                    args: vec![r_prod],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                payload_ty,
                O,
            );
            let bx = b.op(
                miss_bb,
                zc_marker(s_boxnew, s_dummy, vec![cloned], 804),
                JS_VAL,
                O,
            );
            b.effect(
                miss_bb,
                zc_marker(s_slotset, s_dummy, vec![cache, s0, bx], 805),
                O,
            );
            b.terminate(
                miss_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![produced],
                }),
            );

            let raw = b.op(
                hit_bb,
                zc_marker(s_slotget, s_dummy, vec![cache, s0], 806),
                JS_VAL,
                O,
            );
            let cc = b.op(
                hit_bb,
                OpKind::Aggregate {
                    ty: clone_clos_ty,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                clone_clos_ty,
                O,
            );
            let loaded = b.op(
                hit_bb,
                zc_marker(s_boxref, s_dummy, vec![raw, cc], 807),
                payload_ty,
                O,
            );
            b.terminate(
                hit_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![loaded],
                }),
            );

            match kind {
                "closure_returns_cache" => {
                    b.terminate(join_bb, RTerm::Return(Some(cache)));
                }
                "closure_returns_cached_value" => {
                    b.terminate(join_bb, RTerm::Return(Some(j_val)));
                }
                _ => {
                    let u = b.op(join_bb, OpKind::Const(ConstTree::Unit), UNIT, O);
                    b.terminate(join_bb, RTerm::Return(Some(u)));
                }
            }
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("patch_clos verifies")
        };

        let comp_fn = {
            let mut b = FuncBuilder::new(
                comp_fn_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let ctrl = b.param(U32, O);
            let n4 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 4,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let cache = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(808),
                        link_name: s_dummy,
                    },
                    args: vec![n4],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
                },
                JS_VAL,
                O,
            );
            let env = b.op(
                e,
                OpKind::Aggregate {
                    ty: patch_clos_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ctrl, cache],
                },
                patch_clos_ty,
                O,
            );
            if kind == "closure_address_taken" {
                let _fp = b.op(
                    e,
                    OpKind::Const(ConstTree::Global {
                        target: GlobalReference::Function(
                            mires_object::jir::semantic::DirectItemRef {
                                item: patch_clos_id,
                                link_name: s_patch_clos,
                            },
                        ),
                        offset: 0,
                    }),
                    JS_VAL,
                    O,
                );
            }
            let cb_sec = if kind == "callback_once_needs_drop" {
                s_cbonce
            } else {
                s_cb0
            };
            let cb = b.op(e, zc_marker(cb_sec, s_dummy, vec![env], 809), JS_VAL, O);
            b.terminate(e, RTerm::Return(Some(cb)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("comp_fn verifies")
        };

        let mut table = BTreeMap::new();
        let mut comp_item = mk_item("neg_comp", comp_fn_id, &interns, &["neg_patch_clos"]);
        comp_item.linkage = Linkage::rooted("neg_comp".into());
        table.insert(JsName::from("neg_comp"), comp_item);

        let mut patch_item = mk_item(
            "neg_patch_clos",
            patch_clos_id,
            &interns,
            &["neg_clone", "clone_clos"],
        );
        if kind == "closure_exported" {
            patch_item.linkage = Linkage::rooted("neg_patch_clos".into());
        }
        table.insert(JsName::from("neg_patch_clos"), patch_item);
        table.insert(
            JsName::from("neg_clone"),
            mk_item("neg_clone", clone_fn_id, &interns, &[]),
        );
        table.insert(
            JsName::from("clone_clos"),
            mk_item("clone_clos", clone_clos_id, &interns, &["neg_clone"]),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("neg_comp"), Ok(comp_fn));
        funcs.insert(JsName::from("neg_patch_clos"), Ok(patch_clos_fn));
        funcs.insert(JsName::from("neg_clone"), Ok(clone_fn));
        funcs.insert(JsName::from("clone_clos"), Ok(clone_clos_fn));

        if kind == "closure_second_non_private_site" {
            let bad_comp = {
                let mut b = FuncBuilder::new(
                    bad_comp_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 2,
                            ..AbiSignature::default()
                        },
                        arguments: vec![U32, JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let ctrl = b.param(U32, O);
                let ext_cache = b.param(JS_VAL, O);
                let env = b.op(
                    e,
                    OpKind::Aggregate {
                        ty: patch_clos_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ctrl, ext_cache],
                    },
                    patch_clos_ty,
                    O,
                );
                let cb = b.op(e, zc_marker(s_cb0, s_dummy, vec![env], 810), JS_VAL, O);
                b.terminate(e, RTerm::Return(Some(cb)));
                b.finish()
                    .into_verified::<PreAbi>(&interns.types)
                    .expect("bad_comp verifies")
            };
            let mut bad_item = mk_item("neg_bad_comp", bad_comp_id, &interns, &["neg_patch_clos"]);
            bad_item.linkage = Linkage::rooted("neg_bad_comp".into());
            table.insert(JsName::from("neg_bad_comp"), bad_item);
            funcs.insert(JsName::from("neg_bad_comp"), Ok(bad_comp));
        }

        let live: BTreeSet<JsName> = funcs.keys().cloned().collect();
        let mut items_idx = ItemIndex::new();
        items_idx.insert(
            patch_clos_id,
            ItemEntry {
                name: "neg_patch_clos".to_owned(),
                params: Some(1),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![ref_patch_clos_ty],
                result: Some(clos_ret_ty),
            },
        );
        items_idx.insert(
            clone_clos_id,
            ItemEntry {
                name: "clone_clos".to_owned(),
                params: Some(2),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![clone_clos_ty, ref_payload_ty],
                result: Some(payload_ty),
            },
        );
        elide_memo_host_box_clones(
            &mut table,
            &mut funcs,
            &live,
            &items_idx,
            &native_heap_plan(),
        )
    };

    // Sanity check: the clean baseline MUST elide, proving each negative test fails solely
    // because of its injected hazard.
    assert!(
        run_negative("clean").contains(&JsName::from("neg_patch_clos")),
        "clean Callback0 baseline must elide"
    );
    for kind in [
        "cache_escapes_in_closure",
        "closure_returns_cache",
        "closure_exported",
        "closure_address_taken",
        "closure_second_non_private_site",
        "callback_once_needs_drop",
        "closure_returns_cached_value",
    ] {
        let touched = run_negative(kind);
        assert!(
            touched.is_empty(),
            "Pass 5.4 MUST fail closed on `{kind}`, got touched={touched:?}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "builds nested-closure Direct-DOM island with live host marker stubs, multi-branch CellStore, and ControlFlow/Tuple((), T) loop"
)]
fn elides_memo_host_box_through_nested_js_fn_closure_marker_stub_and_multi_branch_cell() {
    #[derive(Clone, Copy, Eq, PartialEq)]
    enum Case {
        Clean,
        MutatesMultiBranchCell,
        StubCalledOrdinarily,
        MutatesTupleNonZstField,
    }

    let run_case = |case: Case| -> (BTreeSet<JsName>, Func, Interns) {
        let mut interns = base_interns();
        let plain_js = |id: TypeId, is_indirect: bool, needs_clone: bool| JsFacts {
            is_indirect,
            needs_clone,
            ..JsFacts::plain(id)
        };
        let nz4 = std::num::NonZeroU64::new(4).unwrap();
        let s_name = interns.intern_str("SectionSpec");
        let s_val = interns.intern_str("id");
        let s_cont = interns.intern_str("Continue");
        let s_brk = interns.intern_str("Break");
        let s_f0 = interns.intern_str("_0");
        let payload_ty = TypeId(7501);
        let ref_payload_ty = TypeId(7502);
        let mut_ref_payload_ty = TypeId(7503);
        let clone_clos_ty = TypeId(7504);
        let inner_clos_ty = TypeId(7505);
        let ref_inner_clos_ty = TypeId(7506);
        let outer_clos_ty = TypeId(7507);
        let ref_outer_clos_ty = TypeId(7508);
        let cf_enum_ty = TypeId(7509);
        let unit_payload_tuple_ty = TypeId(7510);

        interns.intern_type(TypeDescriptor {
            id: payload_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 7501,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(payload_ty, true, true),
        });
        let mut rp = TypeDescriptor {
            id: ref_payload_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: payload_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(ref_payload_ty, false, false),
        };
        rp.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(rp);
        let mut mrp = TypeDescriptor {
            id: mut_ref_payload_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: payload_ty,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(mut_ref_payload_ty, false, false),
        };
        mrp.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(mrp);

        let clone_clos_def = DefinitionId {
            crate_id: 7,
            local_hash: 7504,
        };
        let clone_clos_id = ItemId {
            definition: clone_clos_def,
            instantiation: clone_clos_ty.0,
        };
        interns.intern_type(TypeDescriptor {
            id: clone_clos_ty,
            name: None,
            kind: TypeKind::Closure {
                def: clone_clos_def,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::zst(),
            js: plain_js(clone_clos_ty, false, false),
        });

        let inner_clos_def = DefinitionId {
            crate_id: 7,
            local_hash: 7505,
        };
        interns.intern_type(TypeDescriptor {
            id: inner_clos_ty,
            name: None,
            kind: TypeKind::Closure {
                def: inner_clos_def,
                upvars: vec![U32, JS_VAL],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: plain_js(inner_clos_ty, true, false),
        });
        let mut ric = TypeDescriptor {
            id: ref_inner_clos_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: inner_clos_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(ref_inner_clos_ty, false, false),
        };
        ric.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(ric);

        let outer_clos_def = DefinitionId {
            crate_id: 7,
            local_hash: 7507,
        };
        let outer_clos_id = ItemId {
            definition: outer_clos_def,
            instantiation: outer_clos_ty.0,
        };
        interns.intern_type(TypeDescriptor {
            id: outer_clos_ty,
            name: None,
            kind: TypeKind::Closure {
                def: outer_clos_def,
                upvars: vec![inner_clos_ty],
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::sized(8, nz4),
            js: plain_js(outer_clos_ty, true, false),
        });
        let mut roc = TypeDescriptor {
            id: ref_outer_clos_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: outer_clos_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(ref_outer_clos_ty, false, false),
        };
        roc.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.intern_type(roc);

        interns.intern_type(TypeDescriptor {
            id: cf_enum_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 7509,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        crate::jir::types::VariantDescriptor {
                            name: s_cont,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: UNIT,
                                offset: 4,
                            }]),
                            logical_discr: 0,
                        },
                        crate::jir::types::VariantDescriptor {
                            name: s_brk,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: payload_ty,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: crate::jir::types::EnumTagLayout::Direct(IntWidth::W32),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, nz4),
            js: plain_js(cf_enum_ty, true, false),
        });
        interns.intern_type(TypeDescriptor {
            id: unit_payload_tuple_ty,
            name: None,
            kind: TypeKind::Tuple(vec![UNIT, payload_ty]),
            layout: LayoutFacts::sized(4, nz4),
            js: plain_js(unit_payload_tuple_ty, true, false),
        });

        let s_dummy = interns.intern_str("dummy");
        let s_slotget = interns.intern_str("mires.host.slotget");
        let s_slotset = interns.intern_str("mires.host.slotset");
        let s_stricteq = interns.intern_str("mires.host.stricteq");
        let s_boxnew = interns.intern_str("mires.host.boxnew");
        let s_boxref = interns.intern_str("mires.host.boxref");
        let s_cb0 = interns.intern_str("mires.host.callback0");
        let s_clone_fn = interns.intern_str("spec_clone");
        let s_eval_fn = interns.intern_str("decode_cached_nested");
        let s_patch_fn = interns.intern_str("patch_nested");
        let s_cb0_stub = interns.intern_str("host_callback0_stub");
        let s_boxref_stub = interns.intern_str("host_box_ref_stub");
        let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
        let sink_bytes = interns.intern_bytes(&encode_extern("dom", "setText"));

        let clone_fn_id = mk_id(850);
        let eval_fn_id = mk_id(851);
        let patch_fn_id = mk_id(852);
        let comp_fn_id = mk_id(853);
        let cb0_stub_id = mk_id(854);
        let boxref_stub_id = mk_id(855);
        let bad_caller_id = mk_id(856);

        let clone_fn = {
            let mut b = FuncBuilder::new(
                clone_fn_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_payload_ty],
                    result: payload_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let pr = b.param(ref_payload_ty, O);
            let d = b.op(e, OpKind::Deref(pr), payload_ty, O);
            let fv = b.op(
                e,
                OpKind::Field {
                    base: d,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            let agg = b.op(
                e,
                OpKind::Aggregate {
                    ty: payload_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![fv],
                },
                payload_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(agg)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("clone_fn verifies")
        };

        let clone_clos_fn = {
            let mut b = FuncBuilder::new(
                clone_clos_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![clone_clos_ty, ref_payload_ty],
                    result: payload_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _env = b.param(clone_clos_ty, O);
            let pr = b.param(ref_payload_ty, O);
            let out = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: clone_fn_id,
                        link_name: s_clone_fn,
                    },
                    args: vec![pr],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                payload_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(out)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("clone_clos verifies")
        };

        // Live internal Rust stub for `mires.host.boxref`: calls `clone_clos` directly,
        // reproducing how dead `host_box_ref` stubs in `live` poisoned `RTerm::Return`.
        let boxref_stub_fn = {
            let mut b = FuncBuilder::new(
                boxref_stub_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL, clone_clos_ty],
                    result: payload_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _bx = b.param(JS_VAL, O);
            let clos = b.param(clone_clos_ty, O);
            let z = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let tmp = b.op(
                e,
                OpKind::Aggregate {
                    ty: payload_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![z],
                },
                payload_ty,
                O,
            );
            let r_tmp = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(tmp),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_payload_ty,
                O,
            );
            let res = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: clone_clos_id,
                        link_name: s_dummy,
                    },
                    args: vec![clos, r_tmp],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                payload_ty,
                O,
            );
            b.terminate(e, RTerm::Return(Some(res)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("boxref_stub verifies")
        };

        // `decode_cached_nested(cache, dep_slot, val_slot, raw_dep) -> SectionSpec`.
        let eval_fn = {
            let mut b = FuncBuilder::new(
                eval_fn_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 4,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL, U32, U32, U32],
                    result: payload_ty,
                },
            );
            let e = FuncBuilder::ENTRY;
            let cache = b.param(JS_VAL, O);
            let dep_slot = b.param(U32, O);
            let val_slot = b.param(U32, O);
            let raw_x = b.param(U32, O);
            let miss_bb = b.block();
            let hit_bb = b.block();
            let join_bb = b.block();
            let j_val = b.block_param(join_bb, payload_ty, O);

            let prev_dep = b.op(
                e,
                zc_marker(s_slotget, s_dummy, vec![cache, dep_slot], 860),
                JS_VAL,
                O,
            );
            let same = b.op(
                e,
                zc_marker(s_stricteq, s_dummy, vec![prev_dep, raw_x], 861),
                BOOL,
                O,
            );
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: same,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::bare(hit_bb),
                    }],
                    default: BlockTarget::bare(miss_bb),
                },
            );

            b.effect(
                miss_bb,
                zc_marker(s_slotset, s_dummy, vec![cache, dep_slot, raw_x], 862),
                O,
            );
            let produced = b.op(
                miss_bb,
                OpKind::Aggregate {
                    ty: payload_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![raw_x],
                },
                payload_ty,
                O,
            );
            let r_prod = b.op(
                miss_bb,
                OpKind::BorrowView {
                    root: Root::Value(produced),
                    path: Vec::new(),
                    mutable: false,
                },
                ref_payload_ty,
                O,
            );
            let cloned = b.op(
                miss_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: clone_fn_id,
                        link_name: s_clone_fn,
                    },
                    args: vec![r_prod],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                payload_ty,
                O,
            );
            let bx = b.op(
                miss_bb,
                zc_marker(s_boxnew, s_dummy, vec![cloned], 863),
                JS_VAL,
                O,
            );
            b.effect(
                miss_bb,
                zc_marker(s_slotset, s_dummy, vec![cache, val_slot, bx], 864),
                O,
            );
            b.terminate(
                miss_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![produced],
                }),
            );

            let raw = b.op(
                hit_bb,
                zc_marker(s_slotget, s_dummy, vec![cache, val_slot], 865),
                JS_VAL,
                O,
            );
            let cc = b.op(
                hit_bb,
                OpKind::Aggregate {
                    ty: clone_clos_ty,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                clone_clos_ty,
                O,
            );
            // Direct callee link_name points at the live Rust marker stub `host_box_ref_stub`.
            let loaded = b.op(
                hit_bb,
                zc_marker(s_boxref, s_boxref_stub, vec![raw, cc], 866),
                payload_ty,
                O,
            );
            b.terminate(
                hit_bb,
                RTerm::Goto(BlockTarget {
                    block: join_bb,
                    args: vec![loaded],
                }),
            );
            b.terminate(join_bb, RTerm::Return(Some(j_val)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("eval_fn verifies")
        };

        // `patch_nested(ctrl, cache)`: calls `decode_cached_nested` on 2 branches storing into
        // the same local `Cell`, then loops through `ControlFlow(Unit | Payload)` +
        // `Tuple(Unit, Payload)` to exercise ZST filtering and `single_non_zst_field`.
        let patch_fn = {
            let mut b = FuncBuilder::new(
                patch_fn_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 2,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32, JS_VAL],
                    result: UNIT,
                },
            );
            let e = FuncBuilder::ENTRY;
            let ctrl = b.param(U32, O);
            let cache = b.param(JS_VAL, O);
            let b_left = b.block();
            let b_right = b.block();
            let b_merge = b.block();
            let b_loop = b.block();
            let b_exit = b.block();
            let loop_p = b.block_param(b_loop, payload_ty, O);

            let c0 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let c1 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let cell_decoded = b.cell(payload_ty, false, O);
            b.effect(e, OpKind::CellAlloc(cell_decoded), O);
            let cond = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Ne,
                    l: ctrl,
                    r: c0,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::bare(b_left),
                    }],
                    default: BlockTarget::bare(b_right),
                },
            );

            let d_left = b.op(
                b_left,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: eval_fn_id,
                        link_name: s_eval_fn,
                    },
                    args: vec![cache, c0, c1, ctrl],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                payload_ty,
                O,
            );
            b.effect(
                b_left,
                OpKind::CellStore {
                    cell: cell_decoded,
                    v: d_left,
                },
                O,
            );
            b.terminate(b_left, RTerm::Goto(BlockTarget::bare(b_merge)));

            let d_right = b.op(
                b_right,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: eval_fn_id,
                        link_name: s_eval_fn,
                    },
                    args: vec![cache, c0, c1, ctrl],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                payload_ty,
                O,
            );
            b.effect(
                b_right,
                OpKind::CellStore {
                    cell: cell_decoded,
                    v: d_right,
                },
                O,
            );
            b.terminate(b_right, RTerm::Goto(BlockTarget::bare(b_merge)));

            if case == Case::MutatesMultiBranchCell {
                let mut_ref = b.op(
                    b_merge,
                    OpKind::BorrowView {
                        root: Root::Cell(cell_decoded),
                        path: Vec::new(),
                        mutable: true,
                    },
                    mut_ref_payload_ty,
                    O,
                );
                let fresh = b.op(
                    b_merge,
                    OpKind::Aggregate {
                        ty: payload_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![c1],
                    },
                    payload_ty,
                    O,
                );
                b.effect(
                    b_merge,
                    OpKind::StoreThrough {
                        ptr: mut_ref,
                        v: fresh,
                    },
                    O,
                );
            }
            let loaded_spec = b.op(b_merge, OpKind::CellLoad(cell_decoded), payload_ty, O);
            b.terminate(
                b_merge,
                RTerm::Goto(BlockTarget {
                    block: b_loop,
                    args: vec![loaded_spec],
                }),
            );

            // Loop exercising `ControlFlow::Break(loop_p)` -> `Field(variant 0, 0) -> ()` ->
            // `Tuple((), loop_p)` -> `Field(1)` back-edge!
            let cf_val = b.op(
                b_loop,
                OpKind::Aggregate {
                    ty: cf_enum_ty,
                    variant: 1,
                    active_field: None,
                    fields: vec![loop_p],
                },
                cf_enum_ty,
                O,
            );
            let zst_unit = b.op(
                b_loop,
                OpKind::Field {
                    base: cf_val,
                    variant: Some(0),
                    field: 0,
                },
                UNIT,
                O,
            );
            let tup = b.op(
                b_loop,
                OpKind::Aggregate {
                    ty: unit_payload_tuple_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![zst_unit, loop_p],
                },
                unit_payload_tuple_ty,
                O,
            );
            let next_p = b.op(
                b_loop,
                OpKind::Field {
                    base: tup,
                    variant: None,
                    field: 1,
                },
                payload_ty,
                O,
            );
            if case == Case::MutatesTupleNonZstField {
                let mr = b.op(
                    b_loop,
                    OpKind::BorrowView {
                        root: Root::Value(next_p),
                        path: Vec::new(),
                        mutable: true,
                    },
                    mut_ref_payload_ty,
                    O,
                );
                let fresh = b.op(
                    b_loop,
                    OpKind::Aggregate {
                        ty: payload_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![c0],
                    },
                    payload_ty,
                    O,
                );
                b.effect(b_loop, OpKind::StoreThrough { ptr: mr, v: fresh }, O);
            }
            let id_u32 = b.op(
                b_loop,
                OpKind::Field {
                    base: next_p,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            b.effect(
                b_loop,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(867),
                        link_name: s_dummy,
                    },
                    args: vec![id_u32],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(sink_bytes)),
                },
                O,
            );
            b.terminate(
                b_loop,
                RTerm::Switch {
                    scrut: cond,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget {
                            block: b_loop,
                            args: vec![next_p],
                        },
                    }],
                    default: BlockTarget::bare(b_exit),
                },
            );
            let u = b.op(b_exit, OpKind::Const(ConstTree::Unit), UNIT, O);
            b.terminate(b_exit, RTerm::Return(Some(u)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("patch_fn verifies")
        };

        // Outer `JsFn::new` adapter closure taking `&OuterClosure([InnerClosure([ctrl, cache])])`.
        let outer_clos_fn = {
            let mut b = FuncBuilder::new(
                outer_clos_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![ref_outer_clos_ty],
                    result: UNIT,
                },
            );
            let e = FuncBuilder::ENTRY;
            let outer_ref = b.param(ref_outer_clos_ty, O);
            let inner_ref = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(outer_ref),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: inner_clos_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_inner_clos_ty,
                O,
            );
            let inner_val = b.op(e, OpKind::Deref(inner_ref), inner_clos_ty, O);
            let ctrl = b.op(
                e,
                OpKind::Field {
                    base: inner_val,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            let cache = b.op(
                e,
                OpKind::Field {
                    base: inner_val,
                    variant: None,
                    field: 1,
                },
                JS_VAL,
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: patch_fn_id,
                        link_name: s_patch_fn,
                    },
                    args: vec![ctrl, cache],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let u = b.op(e, OpKind::Const(ConstTree::Unit), UNIT, O);
            b.terminate(e, RTerm::Return(Some(u)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("outer_clos verifies")
        };

        // Live internal Rust stub for `mires.host.callback0`: takes `OuterClosure` by value
        // and calls `patch_nested(outer.0.0, outer.0.1)` directly (just like real
        // `mires::host::host_callback0` after inlining `into_js_callback::closure_0`!).
        let cb0_stub_fn = {
            let mut b = FuncBuilder::new(
                cb0_stub_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![outer_clos_ty],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let outer_val = b.param(outer_clos_ty, O);
            let inner_val = b.op(
                e,
                OpKind::Field {
                    base: outer_val,
                    variant: None,
                    field: 0,
                },
                inner_clos_ty,
                O,
            );
            let ctrl = b.op(
                e,
                OpKind::Field {
                    base: inner_val,
                    variant: None,
                    field: 0,
                },
                U32,
                O,
            );
            let cache = b.op(
                e,
                OpKind::Field {
                    base: inner_val,
                    variant: None,
                    field: 1,
                },
                JS_VAL,
                O,
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: patch_fn_id,
                        link_name: s_patch_fn,
                    },
                    args: vec![ctrl, cache],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            b.terminate(e, RTerm::Return(Some(cache)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("cb0_stub verifies")
        };

        // Exported root island wrapper `comp_nested(ctrl)`.
        let comp_fn = {
            let mut b = FuncBuilder::new(
                comp_fn_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![U32],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let ctrl = b.param(U32, O);
            let n6 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 6,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let cache = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(868),
                        link_name: s_dummy,
                    },
                    args: vec![n6],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
                },
                JS_VAL,
                O,
            );
            let inner = b.op(
                e,
                OpKind::Aggregate {
                    ty: inner_clos_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ctrl, cache],
                },
                inner_clos_ty,
                O,
            );
            let outer = b.op(
                e,
                OpKind::Aggregate {
                    ty: outer_clos_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![inner],
                },
                outer_clos_ty,
                O,
            );
            // Direct callee link_name points at the live Rust stub `host_callback0_stub`.
            let cb = b.op(e, zc_marker(s_cb0, s_cb0_stub, vec![outer], 869), JS_VAL, O);
            b.terminate(e, RTerm::Return(Some(cb)));
            b.finish()
                .into_verified::<PreAbi>(&interns.types)
                .expect("comp_fn verifies")
        };

        let mut table = BTreeMap::new();
        let mut comp_item = mk_item(
            "comp_nested",
            comp_fn_id,
            &interns,
            &["outer_clos", "host_callback0_stub"],
        );
        comp_item.linkage = Linkage::rooted("comp_nested".into());
        table.insert(JsName::from("comp_nested"), comp_item);
        table.insert(
            JsName::from("outer_clos"),
            mk_item("outer_clos", outer_clos_id, &interns, &["patch_nested"]),
        );
        table.insert(
            JsName::from("host_callback0_stub"),
            mk_item(
                "host_callback0_stub",
                cb0_stub_id,
                &interns,
                &["patch_nested"],
            ),
        );
        table.insert(
            JsName::from("host_box_ref_stub"),
            mk_item(
                "host_box_ref_stub",
                boxref_stub_id,
                &interns,
                &["clone_clos"],
            ),
        );
        table.insert(
            JsName::from("patch_nested"),
            mk_item(
                "patch_nested",
                patch_fn_id,
                &interns,
                &["decode_cached_nested"],
            ),
        );
        table.insert(
            JsName::from("decode_cached_nested"),
            mk_item(
                "decode_cached_nested",
                eval_fn_id,
                &interns,
                &["spec_clone", "clone_clos", "host_box_ref_stub"],
            ),
        );
        table.insert(
            JsName::from("spec_clone"),
            mk_item("spec_clone", clone_fn_id, &interns, &[]),
        );
        table.insert(
            JsName::from("clone_clos"),
            mk_item("clone_clos", clone_clos_id, &interns, &["spec_clone"]),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::from("comp_nested"), Ok(comp_fn));
        funcs.insert(JsName::from("outer_clos"), Ok(outer_clos_fn));
        funcs.insert(JsName::from("host_callback0_stub"), Ok(cb0_stub_fn));
        funcs.insert(JsName::from("host_box_ref_stub"), Ok(boxref_stub_fn));
        funcs.insert(JsName::from("patch_nested"), Ok(patch_fn));
        funcs.insert(JsName::from("decode_cached_nested"), Ok(eval_fn));
        funcs.insert(JsName::from("spec_clone"), Ok(clone_fn));
        funcs.insert(JsName::from("clone_clos"), Ok(clone_clos_fn));

        if case == Case::StubCalledOrdinarily {
            // An exported caller directly invokes `host_callback0_stub` with an external
            // non-private cache via `CallSemantic::Ordinary`, so the stub IS genuinely
            // reachable and Pass 5.4 MUST fail closed!
            let bad_fn = {
                let mut b = FuncBuilder::new(
                    bad_caller_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 2,
                            ..AbiSignature::default()
                        },
                        arguments: vec![U32, JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let ctrl = b.param(U32, O);
                let ext_cache = b.param(JS_VAL, O);
                let inner = b.op(
                    e,
                    OpKind::Aggregate {
                        ty: inner_clos_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ctrl, ext_cache],
                    },
                    inner_clos_ty,
                    O,
                );
                let outer = b.op(
                    e,
                    OpKind::Aggregate {
                        ty: outer_clos_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![inner],
                    },
                    outer_clos_ty,
                    O,
                );
                let res = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: cb0_stub_id,
                            link_name: s_cb0_stub,
                        },
                        args: vec![outer],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    JS_VAL,
                    O,
                );
                b.terminate(e, RTerm::Return(Some(res)));
                b.finish()
                    .into_verified::<PreAbi>(&interns.types)
                    .expect("bad_fn verifies")
            };
            let mut bad_item = mk_item(
                "bad_ordinary_stub_caller",
                bad_caller_id,
                &interns,
                &["host_callback0_stub"],
            );
            bad_item.linkage = Linkage::rooted("bad_ordinary_stub_caller".into());
            table.insert(JsName::from("bad_ordinary_stub_caller"), bad_item);
            funcs.insert(JsName::from("bad_ordinary_stub_caller"), Ok(bad_fn));
        }

        let live: BTreeSet<JsName> = funcs.keys().cloned().collect();
        let mut items_idx = ItemIndex::new();
        items_idx.insert(
            outer_clos_id,
            ItemEntry {
                name: "outer_clos".to_owned(),
                params: Some(1),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![ref_outer_clos_ty],
                result: Some(UNIT),
            },
        );
        items_idx.insert(
            clone_clos_id,
            ItemEntry {
                name: "clone_clos".to_owned(),
                params: Some(2),
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
                arguments: vec![clone_clos_ty, ref_payload_ty],
                result: Some(payload_ty),
            },
        );

        let touched = elide_memo_host_box_clones(
            &mut table,
            &mut funcs,
            &live,
            &items_idx,
            &native_heap_plan(),
        );
        let out_fn = funcs[&JsName::from("decode_cached_nested")]
            .as_ref()
            .expect("valid")
            .as_func()
            .clone();
        let out_interns = table[&JsName::from("decode_cached_nested")]
            .jir
            .interns()
            .expect("interns")
            .clone();
        (touched, out_fn, out_interns)
    };

    let (touched, out_fn, out_interns) = run_case(Case::Clean);
    assert!(
        touched.contains(&JsName::from("decode_cached_nested")),
        "nested JsFn::new closure + intercepted host marker stubs + multi-branch CellStore + ControlFlow/Tuple((), T) loop must elide, got {touched:?}"
    );
    let mut saw_rawtojs = false;
    let mut saw_rawfromjs = false;
    for blk in &out_fn.blocks {
        for op in blk.all_ops() {
            let intr = call_host_intrinsic(op, &out_interns);
            assert!(
                !matches!(intr, Some(HostIntrinsic::BoxNew | HostIntrinsic::BoxRef)),
                "residual HostBox op in rewritten decode_cached_nested: {intr:?}"
            );
            if intr == Some(HostIntrinsic::RawToJs) {
                saw_rawtojs = true;
            }
            if intr == Some(HostIntrinsic::RawFromJs) {
                saw_rawfromjs = true;
            }
        }
    }
    assert!(
        saw_rawtojs && saw_rawfromjs,
        "expected both RawToJs and RawFromJs in rewritten decode_cached_nested"
    );

    for (label, case) in [
        ("mutates_multi_branch_cell", Case::MutatesMultiBranchCell),
        ("stub_called_ordinarily", Case::StubCalledOrdinarily),
        ("mutates_tuple_non_zst_field", Case::MutatesTupleNonZstField),
    ] {
        let (neg_touched, _, _) = run_case(case);
        assert!(
            neg_touched.is_empty(),
            "Pass 5.4 MUST fail closed on `{label}`, got touched={neg_touched:?}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end JIR-R fixture exercising all shared React SSA analysis facts together"
)]
fn shared_analysis_classifies_anchors_hooks_stability_jsx_and_boxref_fields() {
    use super::analysis::{
        analyze_program, eq_class_of, field_path_ty, is_raw_js_slot_storable, BoxRefReadSummary,
        EqClass, FunctionReactAnalysis, HookReturnSummary,
    };
    use crate::jir::types::FloatWidth;

    let mut interns = base_interns();
    let plain_js = |id: TypeId| JsFacts::plain(id);

    let f64_ty = TypeId(200);
    let str_ty = TypeId(202);
    let vec_u32_ty = TypeId(203);
    let board_ty = TypeId(204);
    let ref_board_ty = TypeId(205);
    let state_pair_ty = TypeId(206);
    let unsafe_cell_ty = TypeId(207);
    let br_fields_clos_ty = TypeId(208);
    let br_whole_clos_ty = TypeId(209);
    let str_ref_ty = TypeId(210);
    let str_unsized_ty = TypeId(211);

    let s_board = interns.intern_str("Board");
    let s_unsafe_cell = interns.intern_str("UnsafeCell");
    let s_string = interns.intern_str("String");
    let s_vec = interns.intern_str("Vec");
    let s_alpha = interns.intern_str("alpha");
    let s_div = interns.intern_str("div");
    let s_use_state_wrap = interns.intern_str("use_state_wrap");
    let s_use_ref_wrap = interns.intern_str("use_ref_wrap");
    let s_custom_hook = interns.intern_str("use_derived_custom");
    let s_panel = interns.intern_str("render_panel");
    let s_consume_ref = interns.intern_str("consume_board_ref");
    let s_c = interns.intern_str("__c");
    let s_use_state = interns.intern_str("__use_state");
    let s_use_ref = interns.intern_str("__use_ref");
    let s_jsx = interns.intern_str("__jsx");
    let s_propget = interns.intern_str("mires.host.propget");
    let s_slotget = interns.intern_str("mires.host.slotget");
    let s_boxref = interns.intern_str("mires.host.boxref");
    let s_boxnew = interns.intern_str("mires.host.boxnew");

    let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
    let use_state_bytes = interns.intern_bytes(&encode_extern("react", "useState"));
    let use_ref_bytes = interns.intern_bytes(&encode_extern("react", "useRef"));
    let jsx_bytes = interns.intern_bytes(&encode_extern("react/jsx-runtime", "jsx"));

    interns.intern_type(TypeDescriptor {
        id: f64_ty,
        name: None,
        kind: TypeKind::Float(FloatWidth::F64),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: plain_js(f64_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: str_ty,
        name: Some(s_string),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 202,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_string,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: JS_VAL,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: U32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..plain_js(str_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: vec_u32_ty,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 203,
            },
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: JS_VAL,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: U32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..plain_js(vec_u32_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: board_ty,
        name: Some(s_board),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 204,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_board,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: vec_u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: U32,
                        offset: 8,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(2),
                        ty: U32,
                        offset: 12,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..plain_js(board_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: ref_board_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: board_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..plain_js(ref_board_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: state_pair_ty,
        name: None,
        kind: TypeKind::Tuple(vec![JS_VAL, JS_VAL]),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: JS_VAL,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: JS_VAL,
                    offset: 4,
                },
            ])),
            ..plain_js(state_pair_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: unsafe_cell_ty,
        name: Some(s_unsafe_cell),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 207,
            },
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_unsafe_cell,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: U32,
            }),
            peeled: U32,
            ..plain_js(unsafe_cell_ty)
        },
    });
    let br_fields_def = DefinitionId {
        crate_id: 0,
        local_hash: 208,
    };
    let br_whole_def = DefinitionId {
        crate_id: 0,
        local_hash: 209,
    };
    interns.intern_type(TypeDescriptor {
        id: br_fields_clos_ty,
        name: None,
        kind: TypeKind::Closure {
            def: br_fields_def,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::zst(),
        js: plain_js(br_fields_clos_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: br_whole_clos_ty,
        name: None,
        kind: TypeKind::Closure {
            def: br_whole_def,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::zst(),
        js: plain_js(br_whole_clos_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: str_unsized_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: plain_js(str_unsized_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: str_ref_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_unsized_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(str_ref_ty),
    });

    // Verify `eq_class_of`, `is_raw_js_slot_storable`, and `field_path_ty`.
    let heap = native_heap_plan();
    let no_native_heap = native_heap_plan()
        .with_native_string(false)
        .with_native_vec(false);

    assert_eq!(eq_class_of(&interns, &heap, UNIT), EqClass::Zst);
    assert_eq!(eq_class_of(&interns, &heap, U32), EqClass::ScalarEq);
    assert_eq!(eq_class_of(&interns, &heap, BOOL), EqClass::ScalarEq);
    assert_eq!(eq_class_of(&interns, &heap, f64_ty), EqClass::FloatEq);
    assert_eq!(
        eq_class_of(&interns, &heap, JS_VAL),
        EqClass::HandleStrictEq
    );
    assert_eq!(eq_class_of(&interns, &heap, str_ty), EqClass::NativeString);
    assert_eq!(
        eq_class_of(&interns, &no_native_heap, str_ty),
        EqClass::Opaque
    );
    assert_eq!(
        eq_class_of(&interns, &heap, vec_u32_ty),
        EqClass::NativeVec(U32)
    );
    assert_eq!(
        eq_class_of(&interns, &no_native_heap, vec_u32_ty),
        EqClass::Opaque
    );
    assert_eq!(eq_class_of(&interns, &heap, board_ty), EqClass::Structural);
    assert_eq!(
        eq_class_of(&interns, &heap, unsafe_cell_ty),
        EqClass::Opaque
    );
    assert_eq!(eq_class_of(&interns, &heap, ref_board_ty), EqClass::Opaque);
    assert!(is_raw_js_slot_storable(&interns.types, &heap, board_ty));
    assert!(is_raw_js_slot_storable(&interns.types, &heap, vec_u32_ty));
    assert!(!is_raw_js_slot_storable(
        &interns.types,
        &heap,
        ref_board_ty
    ));
    assert!(!is_raw_js_slot_storable(
        &interns.types,
        &heap,
        unsafe_cell_ty
    ));

    let p0 = SmallFieldPath::empty().push(0).unwrap();
    let p1 = SmallFieldPath::empty().push(1).unwrap();
    assert_eq!(
        field_path_ty(&interns.types, board_ty, &p0),
        Some(vec_u32_ty)
    );
    assert_eq!(field_path_ty(&interns.types, board_ty, &p1), Some(U32));

    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };
    let mk_marker = |section: StrId, salt: u64| {
        CallSemantic::Host(HostPayload::Marker {
            section,
            def: synthetic_def(salt),
            helpers: Vec::new(),
        })
    };

    let mut table = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut live = BTreeSet::new();
    let mut item_map: BTreeMap<ItemId, ItemEntry> = BTreeMap::new();

    let mut add_fn = |name: &str,
                      def: DefinitionId,
                      inst: u128,
                      args: Vec<TypeId>,
                      res: TypeId,
                      func: Func,
                      refs: &[&str]| {
        let jn = JsName::new(name.to_owned());
        let id = ItemId {
            definition: def,
            instantiation: inst,
        };
        table.insert(jn.clone(), mk_item(name, id, &interns, refs));
        let verified = func
            .into_verified::<PreAbi>(&interns.types)
            .expect("valid fixture IR");
        funcs.insert(jn.clone(), Ok(verified));
        live.insert(jn);
        item_map.insert(
            id,
            ItemEntry {
                name: name.to_owned(),
                params: Some(args.len()),
                result: Some(res),
                arguments: args,
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
    };

    // 1. use_state_wrap
    let d_usw = DefinitionId {
        crate_id: 1,
        local_hash: 1,
    };
    {
        let id = ItemId {
            definition: d_usw,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![], state_pair_ty));
        let e = FuncBuilder::ENTRY;
        let init = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let pair_raw = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(10),
                        instantiation: 0,
                    },
                    link_name: s_use_state,
                },
                args: vec![init],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(use_state_bytes)),
            },
            JS_VAL,
            O,
        );
        let idx0 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let idx1 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let s0 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(11),
                        instantiation: 0,
                    },
                    link_name: s_slotget,
                },
                args: vec![pair_raw, idx0],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_slotget, 11),
            },
            JS_VAL,
            O,
        );
        let s1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(12),
                        instantiation: 0,
                    },
                    link_name: s_slotget,
                },
                args: vec![pair_raw, idx1],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_slotget, 12),
            },
            JS_VAL,
            O,
        );
        let agg = b.op(
            e,
            OpKind::Aggregate {
                ty: state_pair_ty,
                variant: 0,
                active_field: None,
                fields: vec![s0, s1],
            },
            state_pair_ty,
            O,
        );
        b.terminate(e, RTerm::Return(Some(agg)));
        add_fn(
            "use_state_wrap",
            d_usw,
            0,
            vec![],
            state_pair_ty,
            b.finish(),
            &[],
        );
    }

    // 2. use_ref_wrap
    let d_urw = DefinitionId {
        crate_id: 1,
        local_hash: 2,
    };
    {
        let id = ItemId {
            definition: d_urw,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![], JS_VAL));
        let e = FuncBuilder::ENTRY;
        // The element may be cached, but the wrapper calling useRef(element) must run.
        let tag = b.op(e, OpKind::Const(ConstTree::Str(s_div)), str_ref_ty, O);
        let init = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(14),
                        instantiation: 0,
                    },
                    link_name: s_jsx,
                },
                args: vec![tag],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(jsx_bytes)),
            },
            JS_VAL,
            O,
        );
        let r = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(13),
                        instantiation: 0,
                    },
                    link_name: s_use_ref,
                },
                args: vec![init],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(use_ref_bytes)),
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(r)));
        add_fn("use_ref_wrap", d_urw, 0, vec![], JS_VAL, b.finish(), &[]);
    }

    // 3. use_derived_custom
    let d_ch = DefinitionId {
        crate_id: 1,
        local_hash: 3,
    };
    {
        let id = ItemId {
            definition: d_ch,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![], state_pair_ty));
        let e = FuncBuilder::ENTRY;
        let st = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_usw,
                        instantiation: 0,
                    },
                    link_name: s_use_state_wrap,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            state_pair_ty,
            O,
        );
        b.terminate(e, RTerm::Return(Some(st)));
        add_fn(
            "use_derived_custom",
            d_ch,
            0,
            vec![],
            state_pair_ty,
            b.finish(),
            &["use_state_wrap"],
        );
    }

    // 4. render_panel
    let d_panel = DefinitionId {
        crate_id: 1,
        local_hash: 4,
    };
    {
        let id = ItemId {
            definition: d_panel,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32], JS_VAL));
        let e = FuncBuilder::ENTRY;
        let _x = b.param(U32, O);
        let tag = b.op(e, OpKind::Const(ConstTree::Str(s_div)), str_ref_ty, O);
        let el = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(14),
                        instantiation: 0,
                    },
                    link_name: s_jsx,
                },
                args: vec![tag],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(jsx_bytes)),
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn(
            "render_panel",
            d_panel,
            0,
            vec![U32],
            JS_VAL,
            b.finish(),
            &[],
        );
    }

    // 5. consume_board_ref(&Board) -> u32
    let d_consume = DefinitionId {
        crate_id: 1,
        local_hash: 5,
    };
    {
        let id = ItemId {
            definition: d_consume,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![ref_board_ty], U32));
        let e = FuncBuilder::ENTRY;
        let _br = b.param(ref_board_ty, O);
        let z = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(z)));
        add_fn(
            "consume_board_ref",
            d_consume,
            0,
            vec![ref_board_ty],
            U32,
            b.finish(),
            &[],
        );
    }

    // 6. boxref_fields_clos(env, &Board) -> u32 (reads only field 0 and field 1, NOT field 2!)
    {
        let id = ItemId {
            definition: br_fields_def,
            instantiation: br_fields_clos_ty.0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![br_fields_clos_ty, ref_board_ty], U32));
        let e = FuncBuilder::ENTRY;
        let _env = b.param(br_fields_clos_ty, O);
        let br = b.param(ref_board_ty, O);
        let deref_b = b.op(e, OpKind::Deref(br), board_ty, O);
        let _f0 = b.op(
            e,
            OpKind::Field {
                base: deref_b,
                variant: None,
                field: 0,
            },
            vec_u32_ty,
            O,
        );
        let f1 = b.op(
            e,
            OpKind::Field {
                base: deref_b,
                variant: None,
                field: 1,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(f1)));
        add_fn(
            "boxref_fields_clos",
            br_fields_def,
            br_fields_clos_ty.0,
            vec![br_fields_clos_ty, ref_board_ty],
            U32,
            b.finish(),
            &[],
        );
    }

    // 7. boxref_whole_clos(env, &Board) -> u32 (passes whole &Board to consume_board_ref)
    {
        let id = ItemId {
            definition: br_whole_def,
            instantiation: br_whole_clos_ty.0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![br_whole_clos_ty, ref_board_ty], U32));
        let e = FuncBuilder::ENTRY;
        let _env = b.param(br_whole_clos_ty, O);
        let br = b.param(ref_board_ty, O);
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_consume,
                        instantiation: 0,
                    },
                    link_name: s_consume_ref,
                },
                args: vec![br],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        add_fn(
            "boxref_whole_clos",
            br_whole_def,
            br_whole_clos_ty.0,
            vec![br_whole_clos_ty, ref_board_ty],
            U32,
            b.finish(),
            &["consume_board_ref"],
        );
    }

    // 8. app_c0(raw_props)
    let d_app = DefinitionId {
        crate_id: 1,
        local_hash: 8,
    };
    let (v_raw_alpha, v_state_box, v_setter, v_ref, v_stable_cb, v_panel_el);
    {
        let id = ItemId {
            definition: d_app,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![JS_VAL], JS_VAL));
        let e = FuncBuilder::ENTRY;
        let props = b.param(JS_VAL, O);
        let k_alpha = b.op(e, OpKind::Const(ConstTree::Str(s_alpha)), str_ref_ty, O);
        v_raw_alpha = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(15),
                        instantiation: 0,
                    },
                    link_name: s_propget,
                },
                args: vec![props, k_alpha],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_propget, 15),
            },
            JS_VAL,
            O,
        );
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let _c0 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(16),
                        instantiation: 0,
                    },
                    link_name: s_c,
                },
                args: vec![zero],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            O,
        );
        let hook_pair = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_ch,
                        instantiation: 0,
                    },
                    link_name: s_custom_hook,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            state_pair_ty,
            O,
        );
        v_state_box = b.op(
            e,
            OpKind::Field {
                base: hook_pair,
                variant: None,
                field: 0,
            },
            JS_VAL,
            O,
        );
        v_setter = b.op(
            e,
            OpKind::Field {
                base: hook_pair,
                variant: None,
                field: 1,
            },
            JS_VAL,
            O,
        );
        v_ref = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_urw,
                        instantiation: 0,
                    },
                    link_name: s_use_ref_wrap,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        v_stable_cb = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(17),
                        instantiation: 0,
                    },
                    link_name: s_boxnew,
                },
                args: vec![v_setter],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_boxnew, 17),
            },
            JS_VAL,
            O,
        );
        let c_fields = b.op(
            e,
            OpKind::Aggregate {
                ty: br_fields_clos_ty,
                variant: 0,
                active_field: None,
                fields: vec![],
            },
            br_fields_clos_ty,
            O,
        );
        let _r1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(18),
                        instantiation: 0,
                    },
                    link_name: s_boxref,
                },
                args: vec![v_state_box, c_fields],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_boxref, 18),
            },
            U32,
            O,
        );
        let c_whole = b.op(
            e,
            OpKind::Aggregate {
                ty: br_whole_clos_ty,
                variant: 0,
                active_field: None,
                fields: vec![],
            },
            br_whole_clos_ty,
            O,
        );
        let r2 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(19),
                        instantiation: 0,
                    },
                    link_name: s_boxref,
                },
                args: vec![v_state_box, c_whole],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_boxref, 19),
            },
            U32,
            O,
        );
        v_panel_el = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_panel,
                        instantiation: 0,
                    },
                    link_name: s_panel,
                },
                args: vec![r2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(v_panel_el)));
        add_fn(
            "app_c0",
            d_app,
            0,
            vec![JS_VAL],
            JS_VAL,
            b.finish(),
            &["use_derived_custom", "use_ref_wrap", "render_panel"],
        );
    }

    // 9. legacy_c4()
    let d_leg = DefinitionId {
        crate_id: 1,
        local_hash: 9,
    };
    {
        let id = ItemId {
            definition: d_leg,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![], JS_VAL));
        let e = FuncBuilder::ENTRY;
        let four = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let c4 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(20),
                        instantiation: 0,
                    },
                    link_name: s_c,
                },
                args: vec![four],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(c4)));
        add_fn("legacy_c4", d_leg, 0, vec![], JS_VAL, b.finish(), &[]);
    }

    let items_idx: ItemIndex = item_map;
    let facts = analyze_program(&table, &funcs, &live, &items_idx);

    assert!(facts.c0_anchors.contains_key(&JsName::from("app_c0")));
    assert!(!facts.has_nonzero_cache.contains(&JsName::from("app_c0")));
    assert!(facts.has_nonzero_cache.contains(&JsName::from("legacy_c4")));
    assert!(!facts.c0_anchors.contains_key(&JsName::from("legacy_c4")));

    assert!(facts
        .unconditional_custom_hooks
        .contains(&JsName::from("use_derived_custom")));
    assert_eq!(
        facts.hook_returns.get(&JsName::from("use_state_wrap")),
        Some(&HookReturnSummary::StableFields(BTreeSet::from([1])))
    );
    assert_eq!(
        facts.hook_returns.get(&JsName::from("use_derived_custom")),
        Some(&HookReturnSummary::StableFields(BTreeSet::from([1])))
    );
    assert_eq!(
        facts.hook_returns.get(&JsName::from("use_ref_wrap")),
        Some(&HookReturnSummary::AlwaysStable)
    );
    assert!(facts.produces_jsx.contains(&JsName::from("render_panel")));
    assert!(facts.produces_jsx.contains(&JsName::from("app_c0")));
    assert!(facts.produces_jsx.contains(&JsName::from("use_ref_wrap")));
    assert!(!facts.produces_jsx.contains(&JsName::from("use_state_wrap")));

    assert_eq!(
        facts
            .boxref_field_reads
            .get(&JsName::from("boxref_fields_clos")),
        Some(&BoxRefReadSummary::Fields(BTreeSet::from([p0, p1])))
    );
    assert_eq!(
        facts
            .boxref_field_reads
            .get(&JsName::from("boxref_whole_clos")),
        Some(&BoxRefReadSummary::Whole)
    );

    let app_fn = funcs[&JsName::from("app_c0")].as_ref().unwrap();
    let app_an = FunctionReactAnalysis::analyze(app_fn, &interns, &items_idx, &facts);
    assert!(app_an.raw_prop_reads.contains_key(&v_raw_alpha));
    assert!(!app_an.stable_values[v_raw_alpha]);
    assert!(!app_an.stable_values[v_state_box]);
    assert!(app_an.stable_values[v_setter]);
    assert!(app_an.stable_values[v_ref]);
    assert!(!app_an.jsx_ops.contains(&app_an.du.defs[v_ref].unwrap()));
    assert!(app_an.stable_values[v_stable_cb]);
    assert!(!app_an.stable_values[v_panel_el]);
    let panel_def = app_an.du.defs[v_panel_el].expect("panel def");
    assert!(app_an.jsx_ops.contains(&panel_def));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end JIR-R fixture exercising c(0) scope inference, BoxRefFields, pre-cleanup, and c(0) removal"
)]
fn scopes_memoizes_c0_with_boxref_fields_trivial_params_and_removes_unused_c0() {
    use super::analysis::{analyze_program, FunctionReactAnalysis};
    use crate::opt::memo_slots::is_memo_cache_alloc;
    use mires_object::jir::types::{AdtKind, FieldDescriptor, FieldKey, LayoutFacts};

    let mut interns = base_interns();
    let plain_js = |id: TypeId| JsFacts::plain(id);
    let board_ty = TypeId(1006);
    let ref_board = TypeId(1007);
    let pair_ty = TypeId(1005);
    let js_obj_ty = TypeId(1008);
    let clos_ty = TypeId(1009);
    let str_unsized_ty = TypeId(1010);
    let ref_str = TypeId(1011);

    let s_board = interns.intern_str("Board");
    let s_js_obj = interns.intern_str("JsObject");
    let s_c = interns.intern_str("react_c");
    let s_use_state = interns.intern_str("react_use_state");
    let s_boxref = interns.intern_str(HostIntrinsic::BoxRef.section_name());
    let s_objlit = interns.intern_str(HostIntrinsic::ObjLit.section_name());
    let s_null = interns.intern_str(HostIntrinsic::Null.section_name());
    let s_k_typeof = interns.intern_str("$$typeof");
    let s_k_type = interns.intern_str("type");
    let s_k_key = interns.intern_str("key");
    let s_k_ref = interns.intern_str("ref");
    let s_k_props = interns.intern_str("props");
    let s_k_children = interns.intern_str("children");
    let s_p_tag = interns.intern_str("p");
    let s_sym = interns.intern_str("sym");
    let s_helper = interns.intern_str("rank_ticks");

    let d_helper = DefinitionId {
        crate_id: 1,
        local_hash: 200,
    };
    let d_clos = DefinitionId {
        crate_id: 1,
        local_hash: 201,
    };

    interns.intern_type(TypeDescriptor {
        id: board_ty,
        name: Some(s_board),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 1006,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_board,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: U32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..plain_js(board_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: ref_board,
        name: None,
        kind: TypeKind::Reference {
            pointee: board_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..plain_js(ref_board)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: pair_ty,
        name: None,
        kind: TypeKind::Tuple(vec![JS_VAL, JS_VAL]),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: JS_VAL,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: JS_VAL,
                    offset: 4,
                },
            ])),
            ..plain_js(pair_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: js_obj_ty,
        name: Some(s_js_obj),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 1008,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_js_obj,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: JS_VAL,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(js_obj_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: clos_ty,
        name: None,
        kind: TypeKind::Closure {
            def: d_clos,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::zst(),
        js: plain_js(clos_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: str_unsized_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: plain_js(str_unsized_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_unsized_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(ref_str),
    });

    let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
    let use_state_bytes = interns.intern_bytes(&encode_extern("react", "useState"));

    let o = O;
    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };
    let mk_marker = |sec: StrId, hash: u64| {
        CallSemantic::Host(HostPayload::Marker {
            section: sec,
            def: synthetic_def(hash),
            helpers: vec![],
        })
    };

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut live: BTreeSet<JsName> = BTreeSet::new();
    let mut item_map: BTreeMap<ItemId, ItemEntry> = BTreeMap::new();

    let mut add_fn = |name: &str,
                      def: DefinitionId,
                      inst: u128,
                      args: Vec<TypeId>,
                      ret: TypeId,
                      func: Func,
                      deps: &[&str]| {
        let jn = JsName::new(name.to_owned());
        let id = ItemId {
            definition: def,
            instantiation: inst,
        };
        table.insert(jn.clone(), mk_item(name, id, &interns, deps));
        let verified = func
            .into_verified::<PreAbi>(&interns.types)
            .unwrap_or_else(|e| panic!("test fn {name} invalid: {e:?}"));
        funcs.insert(jn.clone(), Ok(verified));
        live.insert(jn);
        item_map.insert(
            id,
            ItemEntry {
                name: name.to_owned(),
                params: Some(args.len()),
                result: Some(ret),
                arguments: args,
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
    };

    // 0. Nontrivial pure helper (`rank_ticks`, with a loop) called by `board_ticks_clos`.
    {
        let id = ItemId {
            definition: d_helper,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32], U32));
        let e = FuncBuilder::ENTRY;
        let x = b.param(U32, o);
        let loop_bb = b.block();
        let exit_bb = b.block();
        let lp = b.block_param(loop_bb, U32, o);
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: loop_bb,
                args: vec![x],
            }),
        );
        b.terminate(
            loop_bb,
            RTerm::Switch {
                scrut: lp,
                scrut_ty: U32,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(exit_bb),
                }],
                default: BlockTarget {
                    block: loop_bb,
                    args: vec![lp],
                },
            },
        );
        b.terminate(exit_bb, RTerm::Return(Some(lp)));
        add_fn("rank_ticks", d_helper, 0, vec![U32], U32, b.finish(), &[]);
    }

    // 1. BoxRef closure reading only field 0 (`board.ticks`) of a 2-field struct `Board` and
    //    calling nontrivial `rank_ticks(board.ticks)`.
    {
        let id = ItemId {
            definition: d_clos,
            instantiation: clos_ty.0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![clos_ty, ref_board], U32));
        let e = FuncBuilder::ENTRY;
        let _c = b.param(clos_ty, o);
        let rb = b.param(ref_board, o);
        let deref = b.op(e, OpKind::Deref(rb), board_ty, o);
        let f0 = b.op(
            e,
            OpKind::Field {
                base: deref,
                variant: None,
                field: 0,
            },
            U32,
            o,
        );
        let ranked = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_helper,
                        instantiation: 0,
                    },
                    link_name: s_helper,
                },
                args: vec![f0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            o,
        );
        b.terminate(e, RTerm::Return(Some(ranked)));
        add_fn(
            "board_ticks_clos",
            d_clos,
            clos_ty.0,
            vec![clos_ty, ref_board],
            U32,
            b.finish(),
            &["rank_ticks"],
        );
    }

    // 2. Component with `c(0)`, `useState`, `BoxRef(board_ticks_clos)`, a trivial moved block
    //    param (`JsObject`), and an unreachable unwind block referencing `JsObject`.
    let d_comp = DefinitionId {
        crate_id: 1,
        local_hash: 202,
    };
    {
        let id = ItemId {
            definition: d_comp,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![], JS_VAL));
        let e = FuncBuilder::ENTRY;
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            o,
        );
        let _c0 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(30),
                        instantiation: 0,
                    },
                    link_name: s_c,
                },
                args: vec![zero],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            o,
        );
        let st_pair = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(31),
                        instantiation: 0,
                    },
                    link_name: s_use_state,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(use_state_bytes)),
            },
            pair_ty,
            o,
        );
        let board_box = b.op(
            e,
            OpKind::Field {
                base: st_pair,
                variant: None,
                field: 0,
            },
            JS_VAL,
            o,
        );
        let clos_val = b.op(
            e,
            OpKind::Aggregate {
                ty: clos_ty,
                variant: 0,
                active_field: None,
                fields: vec![],
            },
            clos_ty,
            o,
        );
        let ticks = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(32),
                        instantiation: 0,
                    },
                    link_name: s_boxref,
                },
                args: vec![board_box, clos_val],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_boxref, 32),
            },
            U32,
            o,
        );
        let k_ch = b.op(e, OpKind::Const(ConstTree::Str(s_k_children)), ref_str, o);
        let props_raw = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(33),
                        instantiation: 0,
                    },
                    link_name: s_objlit,
                },
                args: vec![k_ch, ticks],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_objlit, 33),
            },
            JS_VAL,
            o,
        );
        let props_obj = b.op(
            e,
            OpKind::Aggregate {
                ty: js_obj_ty,
                variant: 0,
                active_field: None,
                fields: vec![props_raw],
            },
            js_obj_ty,
            o,
        );
        let el_bb = b.block();
        let p_props = b.block_param(el_bb, js_obj_ty, o);
        let dead_unwind_bb = b.block();
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: el_bb,
                args: vec![props_obj],
            }),
        );
        // Unreachable unwind block mimicking `prune_invoke` residue that also references `props_obj`.
        let _dead_mv = b.op(dead_unwind_bb, OpKind::Move(props_obj), js_obj_ty, o);
        b.terminate(dead_unwind_bb, RTerm::Unreachable);

        let moved_props = b.op(el_bb, OpKind::Move(p_props), js_obj_ty, o);
        let inner_props = b.op(
            el_bb,
            OpKind::Field {
                base: moved_props,
                variant: None,
                field: 0,
            },
            JS_VAL,
            o,
        );
        let k0 = b.op(el_bb, OpKind::Const(ConstTree::Str(s_k_typeof)), ref_str, o);
        let v0 = b.op(el_bb, OpKind::Const(ConstTree::Str(s_sym)), ref_str, o);
        let k1 = b.op(el_bb, OpKind::Const(ConstTree::Str(s_k_type)), ref_str, o);
        let v1 = b.op(el_bb, OpKind::Const(ConstTree::Str(s_p_tag)), ref_str, o);
        let k2 = b.op(el_bb, OpKind::Const(ConstTree::Str(s_k_key)), ref_str, o);
        let v2 = b.op(
            el_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(34),
                        instantiation: 0,
                    },
                    link_name: s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_null, 34),
            },
            JS_VAL,
            o,
        );
        let k3 = b.op(el_bb, OpKind::Const(ConstTree::Str(s_k_ref)), ref_str, o);
        let k4 = b.op(el_bb, OpKind::Const(ConstTree::Str(s_k_props)), ref_str, o);
        let el = b.op(
            el_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(35),
                        instantiation: 0,
                    },
                    link_name: s_objlit,
                },
                args: vec![k0, v0, k1, v1, k2, v2, k3, v2, k4, inner_props],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_objlit, 35),
            },
            JS_VAL,
            o,
        );
        b.terminate(el_bb, RTerm::Return(Some(el)));
        add_fn(
            "comp_c0",
            d_comp,
            0,
            vec![],
            JS_VAL,
            b.finish(),
            &["board_ticks_clos"],
        );
    }

    // 3. Component with `c(0)` and zero memoizable scopes: `c(0)` must be stripped.
    let d_noop = DefinitionId {
        crate_id: 1,
        local_hash: 203,
    };
    {
        let id = ItemId {
            definition: d_noop,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32], U32));
        let e = FuncBuilder::ENTRY;
        let x = b.param(U32, o);
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            o,
        );
        let _c0 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(36),
                        instantiation: 0,
                    },
                    link_name: s_c,
                },
                args: vec![zero],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            o,
        );
        let _u = b.op(e, OpKind::Const(ConstTree::Unit), UNIT, o);
        b.terminate(e, RTerm::Return(Some(x)));
        add_fn("noop_c0", d_noop, 0, vec![U32], U32, b.finish(), &[]);
    }

    let heap = native_heap_plan();
    let facts = analyze_program(&table, &funcs, &live, &item_map);
    let comp_an_pre = FunctionReactAnalysis::analyze(
        funcs[&JsName::from("comp_c0")].as_ref().unwrap(),
        &interns,
        &item_map,
        &facts,
    );
    assert!(
        !comp_an_pre.jsx_ops.is_empty(),
        "expected el ObjLit in comp_c0 jsx_ops"
    );
    let touched = super::scopes::memoize_c0_components(
        &mut table, &mut funcs, &live, &item_map, &heap, &facts,
    );
    assert!(touched.contains(&JsName::from("comp_c0")));
    assert!(touched.contains(&JsName::from("noop_c0")));

    // `comp_c0`: `c(N > 0)` allocated, `BoxRefFields` emits `PropGet("$v")`, and `props_obj`
    // (`ObjLit`) was absorbed into the JSX scope (so `ticks`, not `props_obj`, is stored as dep).
    let comp_fn = funcs[&JsName::from("comp_c0")].as_ref().unwrap();
    let comp_interns = table[&JsName::from("comp_c0")].jir.interns().unwrap();
    let mut cache_size = None;
    let mut has_prop_get = false;
    let mut slot_set_count = 0usize;
    for blk in &comp_fn.blocks {
        for op in blk.all_ops() {
            if let Some(sz_v) = crate::opt::memo_slots::is_memo_cache_alloc(op, comp_interns) {
                for b2 in &comp_fn.blocks {
                    for o2 in b2.all_ops() {
                        if o2.result == Some(sz_v) {
                            if let OpKind::Const(ConstTree::Scalar { bits, .. }) = o2.kind {
                                cache_size = Some(bits);
                            }
                        }
                    }
                }
            }
            match call_host_intrinsic(op, comp_interns) {
                Some(HostIntrinsic::PropGet) => has_prop_get = true,
                Some(HostIntrinsic::SlotSet) => slot_set_count += 1,
                _ => {}
            }
        }
    }
    assert!(
        facts
            .nontrivial_fn
            .contains(&JsName::from("board_ticks_clos")),
        "expected board_ticks_clos to be nontrivial"
    );
    assert!(
        matches!(
            facts
                .boxref_field_reads
                .get(&JsName::from("board_ticks_clos")),
            Some(super::analysis::BoxRefReadSummary::Fields(_))
        ),
        "expected BoxRefFields on board_ticks_clos, got {:?}",
        facts
            .boxref_field_reads
            .get(&JsName::from("board_ticks_clos"))
    );
    assert_eq!(
        cache_size,
        Some(2),
        "expected comp_c0 to fuse single-use BoxRef + JSX into 2 slots (BoxRefFields dep + <p>)"
    );
    assert!(
        comp_fn.blocks[crate::jir::repr::RBlockId(1)].params.is_empty(),
        "expected pre-cleanup to peel trivial moved JsObject block param after clearing dead unwind"
    );
    assert!(
        has_prop_get,
        "expected BoxRefFields check to emit PropGet(\"$v\")"
    );
    assert_eq!(
        slot_set_count, 3,
        "expected 3 SlotSet writes (1 BoxRefFields dep refresh + 2 miss stores)"
    );

    // `noop_c0`: `c(0)` anchor must be removed cleanly.
    let noop_fn = funcs[&JsName::from("noop_c0")].as_ref().unwrap();
    let noop_interns = table[&JsName::from("noop_c0")].jir.interns().unwrap();
    let noop_has_c = noop_fn.blocks.iter().any(|blk| {
        blk.all_ops()
            .any(|op| is_memo_cache_alloc(op, noop_interns).is_some())
    });
    assert!(!noop_has_c, "expected unused c(0) anchor to be removed");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end JIR-R test constructing Switch diamond, constant-discriminant Switch, and inline-loop list owner"
)]
fn keyed_lists_memoize_callee_diamond_const_switch_and_inline_loop() {
    let mut interns = base_interns();
    let plain_js = |id: TypeId| JsFacts::plain(id);
    let o = O;
    let opt_js_ty = TypeId(709);
    let builder_ty = TypeId(710);
    let str_unsized_ty = TypeId(711);
    let ref_str = TypeId(712);

    let s_opt = interns.intern_str("Option");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_builder = interns.intern_str("PropsBuilder");

    interns.intern_type(TypeDescriptor {
        id: opt_js_ty,
        name: Some(s_opt),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 2001,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    crate::jir::types::VariantDescriptor {
                        name: s_none,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    crate::jir::types::VariantDescriptor {
                        name: s_some,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: JS_VAL,
                            offset: 4,
                        }]),
                    },
                ]),
                tag_layout: crate::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(opt_js_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: builder_ty,
        name: Some(s_builder),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 2002,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_builder,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: opt_js_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: U32,
                        offset: 8,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..plain_js(builder_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: str_unsized_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: plain_js(str_unsized_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_unsized_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(ref_str),
    });

    let s_c = interns.intern_str("react_c");
    let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
    let s_objlit = interns.intern_str(HostIntrinsic::ObjLit.section_name());
    let s_arrlit = interns.intern_str(HostIntrinsic::ArrLit.section_name());
    let s_null = interns.intern_str(HostIntrinsic::Null.section_name());
    let s_init = interns.intern_str(HostIntrinsic::Init.section_name());
    let s_k_typeof = interns.intern_str("$$typeof");
    let s_k_type = interns.intern_str("type");
    let s_k_key = interns.intern_str("key");
    let s_k_ref = interns.intern_str("ref");
    let s_k_props = interns.intern_str("props");
    let s_k_class = interns.intern_str("className");
    let s_k_id = interns.intern_str("id");
    let s_tr = interns.intern_str("tr");
    let s_sel = interns.intern_str("sel");
    let s_empty = interns.intern_str("");
    let s_render_row = interns.intern_str("render_row");

    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };
    let mk_marker = |sec: StrId, hash: u64| {
        CallSemantic::Host(HostPayload::Marker {
            section: sec,
            def: synthetic_def(hash),
            helpers: vec![],
        })
    };

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut live: BTreeSet<JsName> = BTreeSet::new();
    let mut item_map: BTreeMap<ItemId, ItemEntry> = BTreeMap::new();

    let mut add_fn = |name: &str,
                      def: DefinitionId,
                      args: Vec<TypeId>,
                      ret: TypeId,
                      func: Func,
                      deps: &[&str]| {
        let jn = JsName::new(name.to_owned());
        let id = ItemId {
            definition: def,
            instantiation: 0,
        };
        table.insert(jn.clone(), mk_item(name, id, &interns, deps));
        let verified = func
            .into_verified::<PreAbi>(&interns.types)
            .unwrap_or_else(|e| panic!("test fn {name} invalid: {e:?}"));
        funcs.insert(jn.clone(), Ok(verified));
        live.insert(jn);
        item_map.insert(
            id,
            ItemEntry {
                name: name.to_owned(),
                params: Some(args.len()),
                result: Some(ret),
                arguments: args,
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
    };

    // 1. Pure row helper `render_row(id: u32, cur: u32) -> Element` with:
    //    - 2-branch Switch diamond: `cls = if id == cur { "sel" } else { "" }`
    //    - constant-discriminant Switch over `PropsBuilder { spread: None, id }` whose live arm
    //      builds `props = ObjLit("className", cls, "id", id)` and merges into `el_bb` via a
    //      block param (verifying constant-Switch folding + ObjLit absorption + diamond peeling!).
    let d_row = DefinitionId {
        crate_id: 1,
        local_hash: 301,
    };
    {
        let id = ItemId {
            definition: d_row,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32, U32], JS_VAL));
        let e = FuncBuilder::ENTRY;
        let row_id = b.param(U32, o);
        let cur = b.param(U32, o);
        let sel = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Eq,
                ty: U32,
                l: row_id,
                r: cur,
            },
            BOOL,
            o,
        );
        let t_bb = b.block();
        let f_bb = b.block();
        let sw_bb = b.block();
        let cls_param = b.block_param(sw_bb, ref_str, o);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: sel,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(t_bb),
                }],
                default: BlockTarget::bare(f_bb),
            },
        );
        let s_t = b.op(t_bb, OpKind::Const(ConstTree::Str(s_sel)), ref_str, o);
        b.terminate(
            t_bb,
            RTerm::Goto(BlockTarget {
                block: sw_bb,
                args: vec![s_t],
            }),
        );
        let s_f = b.op(f_bb, OpKind::Const(ConstTree::Str(s_empty)), ref_str, o);
        b.terminate(
            f_bb,
            RTerm::Goto(BlockTarget {
                block: sw_bb,
                args: vec![s_f],
            }),
        );

        let none_v = b.op(
            sw_bb,
            OpKind::Const(ConstTree::Variant {
                variant: VariantIdx(0),
                fields: vec![],
            }),
            opt_js_ty,
            o,
        );
        let bld = b.op(
            sw_bb,
            OpKind::Aggregate {
                ty: builder_ty,
                variant: 0,
                active_field: None,
                fields: vec![none_v, row_id],
            },
            builder_ty,
            o,
        );
        let sp_fld = b.op(
            sw_bb,
            OpKind::Field {
                base: bld,
                variant: None,
                field: 0,
            },
            opt_js_ty,
            o,
        );
        let disc = b.op(sw_bb, OpKind::Discriminant(sp_fld), U32, o);
        let none_arm = b.block();
        let some_arm = b.block();
        let el_bb = b.block();
        let props_param = b.block_param(el_bb, JS_VAL, o);
        b.terminate(
            sw_bb,
            RTerm::Switch {
                scrut: disc,
                scrut_ty: U32,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(none_arm),
                }],
                default: BlockTarget::bare(some_arm),
            },
        );

        let kc = b.op(
            none_arm,
            OpKind::Const(ConstTree::Str(s_k_class)),
            ref_str,
            o,
        );
        let ki = b.op(none_arm, OpKind::Const(ConstTree::Str(s_k_id)), ref_str, o);
        let props_obj = b.op(
            none_arm,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(71),
                        instantiation: 0,
                    },
                    link_name: s_objlit,
                },
                args: vec![kc, cls_param, ki, row_id],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_objlit, 71),
            },
            JS_VAL,
            o,
        );
        b.terminate(
            none_arm,
            RTerm::Goto(BlockTarget {
                block: el_bb,
                args: vec![props_obj],
            }),
        );

        let dead_null = b.op(
            some_arm,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(72),
                        instantiation: 0,
                    },
                    link_name: s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_null, 72),
            },
            JS_VAL,
            o,
        );
        b.terminate(
            some_arm,
            RTerm::Goto(BlockTarget {
                block: el_bb,
                args: vec![dead_null],
            }),
        );

        let u_val = b.op(el_bb, OpKind::Const(ConstTree::Unit), UNIT, o);
        let sym = b.op(
            el_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(73),
                        instantiation: 0,
                    },
                    link_name: s_init,
                },
                args: vec![u_val],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_init, 73),
            },
            JS_VAL,
            o,
        );
        let null_v = b.op(
            el_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(74),
                        instantiation: 0,
                    },
                    link_name: s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_null, 74),
            },
            JS_VAL,
            o,
        );
        let k0 = b.op(el_bb, OpKind::Const(ConstTree::Str(s_k_typeof)), ref_str, o);
        let k1 = b.op(el_bb, OpKind::Const(ConstTree::Str(s_k_type)), ref_str, o);
        let v1 = b.op(el_bb, OpKind::Const(ConstTree::Str(s_tr)), ref_str, o);
        let k2 = b.op(el_bb, OpKind::Const(ConstTree::Str(s_k_key)), ref_str, o);
        let k3 = b.op(el_bb, OpKind::Const(ConstTree::Str(s_k_ref)), ref_str, o);
        let k4 = b.op(el_bb, OpKind::Const(ConstTree::Str(s_k_props)), ref_str, o);
        let el = b.op(
            el_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(75),
                        instantiation: 0,
                    },
                    link_name: s_objlit,
                },
                args: vec![k0, sym, k1, v1, k2, row_id, k3, null_v, k4, props_param],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_objlit, 75),
            },
            JS_VAL,
            o,
        );
        b.terminate(el_bb, RTerm::Return(Some(el)));
        add_fn("render_row", d_row, vec![U32, U32], JS_VAL, b.finish(), &[]);
    }

    // 2. Component `comp_list(n: u32, cur: u32) -> JsValue` with `c(0)` anchor and an inline loop
    //    building a `JsArray` (`ArrLit([])`) while invoking `render_row(i, cur)`.
    let d_comp = DefinitionId {
        crate_id: 1,
        local_hash: 302,
    };
    {
        let id = ItemId {
            definition: d_comp,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32, U32], JS_VAL));
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, o);
        let cur = b.param(U32, o);
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            o,
        );
        let _c0 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(76),
                        instantiation: 0,
                    },
                    link_name: s_c,
                },
                args: vec![zero],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            o,
        );
        let out_arr = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(77),
                        instantiation: 0,
                    },
                    link_name: s_arrlit,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_arrlit, 77),
            },
            JS_VAL,
            o,
        );
        let hdr = b.block();
        let idx = b.block_param(hdr, U32, o);
        let body = b.block();
        let exit = b.block();
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![zero],
            }),
        );
        let cond = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                ty: U32,
                l: idx,
                r: n,
            },
            BOOL,
            o,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(body),
                }],
                default: BlockTarget::bare(exit),
            },
        );
        let _row = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_row,
                        instantiation: 0,
                    },
                    link_name: s_render_row,
                },
                args: vec![idx, cur],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            o,
        );
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            o,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                ty: U32,
                l: idx,
                r: one,
            },
            U32,
            o,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![next_i],
            }),
        );
        b.terminate(exit, RTerm::Return(Some(out_arr)));
        add_fn(
            "comp_list",
            d_comp,
            vec![U32, U32],
            JS_VAL,
            b.finish(),
            &["render_row"],
        );
    }

    let heap = native_heap_plan();
    let touched = run(&mut table, &mut funcs, &live, &item_map, &heap).touched;
    assert!(
        touched.contains(&JsName::from("render_row")),
        "expected render_row to be keyed-instrumented"
    );
    assert!(
        touched.contains(&JsName::from("comp_list")),
        "expected comp_list to own a keyed list cache slot"
    );

    // Verify `render_row` folded the constant Switch, absorbed the inner props ObjLit into
    // `miss_bb` (storing `id` + `sel: bool`, NOT `props_param` or `cur`), and reads `$kc[0]`.
    let row_fn = funcs[&JsName::from("render_row")].as_ref().unwrap();
    let row_interns = table[&JsName::from("render_row")].jir.interns().unwrap();
    let mut has_map_get = false;
    let mut has_map_set = false;
    let mut objlit_blocks: BTreeSet<crate::jir::repr::RBlockId> = BTreeSet::new();
    for (bi, blk) in row_fn.blocks.iter_enumerated() {
        for op in blk.all_ops() {
            if call_host_intrinsic(op, row_interns) == Some(HostIntrinsic::ObjLit) {
                objlit_blocks.insert(bi);
            }
            if let Some(desc) = super::common::decode_extern_desc(op, row_interns) {
                if desc.name == "get" {
                    has_map_get = true;
                }
                if desc.name == "set" {
                    has_map_set = true;
                }
            }
        }
    }
    assert!(
        has_map_get && has_map_set,
        "expected Map.get/set in render_row"
    );
    assert_eq!(
        objlit_blocks.len(),
        1,
        "expected inner props ObjLit to be absorbed into the same miss_bb as element ObjLit"
    );

    // Verify `comp_list` upgraded `c(0)` -> `c(N > 0)` and constructs `new Map()`.
    let comp_fn = funcs[&JsName::from("comp_list")].as_ref().unwrap();
    let comp_interns = table[&JsName::from("comp_list")].jir.interns().unwrap();
    let mut comp_cache_n = None;
    let mut has_map_new = false;
    for blk in &comp_fn.blocks {
        for op in blk.all_ops() {
            if let Some(sz_v) = crate::opt::memo_slots::is_memo_cache_alloc(op, comp_interns) {
                for b2 in &comp_fn.blocks {
                    for o2 in b2.all_ops() {
                        if o2.result == Some(sz_v) {
                            if let OpKind::Const(ConstTree::Scalar { bits, .. }) = o2.kind {
                                comp_cache_n = Some(bits);
                            }
                        }
                    }
                }
            }
            if let Some(desc) = super::common::decode_extern_desc(op, comp_interns) {
                if desc.name == "Map" {
                    has_map_new = true;
                }
            }
        }
    }
    assert!(
        comp_cache_n.is_some_and(|n| n >= 1),
        "expected comp_list c(0) upgraded to c(N >= 1), got {comp_cache_n:?}"
    );
    assert!(
        has_map_new,
        "expected comp_list to allocate new Map() for keyed list"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end JIR-R regression test for in-place BorrowView/StoreThrough mutations on ValueId and Cell"
)]
fn in_place_mutated_value_and_cell_are_never_zero_dep_cached() {
    let mut interns = base_interns();
    let plain_js = |id: TypeId| JsFacts::plain(id);
    let o = O;
    let str_unsized_ty = TypeId(720);
    let ref_str = TypeId(721);
    let pair_ty = TypeId(722);
    let mut_ref_u32 = TypeId(723);
    let s_pair = interns.intern_str("BuilderPair");

    interns.intern_type(TypeDescriptor {
        id: str_unsized_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: plain_js(str_unsized_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_unsized_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(ref_str),
    });
    interns.intern_type(TypeDescriptor {
        id: pair_ty,
        name: Some(s_pair),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 2101,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_pair,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: U32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..plain_js(pair_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: mut_ref_u32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(mut_ref_u32),
    });

    let s_c = interns.intern_str("react_c");
    let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
    let s_objlit = interns.intern_str(HostIntrinsic::ObjLit.section_name());
    let s_null = interns.intern_str(HostIntrinsic::Null.section_name());
    let s_init = interns.intern_str(HostIntrinsic::Init.section_name());
    let s_k_typeof = interns.intern_str("$$typeof");
    let s_k_type = interns.intern_str("type");
    let s_k_key = interns.intern_str("key");
    let s_k_ref = interns.intern_str("ref");
    let s_k_props = interns.intern_str("props");
    let s_k_val = interns.intern_str("val");
    let s_div = interns.intern_str("div");
    let s_consume = interns.intern_str("consume_pair");

    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };
    let mk_marker = |sec: StrId, hash: u64| {
        CallSemantic::Host(HostPayload::Marker {
            section: sec,
            def: synthetic_def(hash),
            helpers: vec![],
        })
    };

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut live: BTreeSet<JsName> = BTreeSet::new();
    let mut item_map: BTreeMap<ItemId, ItemEntry> = BTreeMap::new();

    let mut add_fn = |name: &str,
                      def: DefinitionId,
                      args: Vec<TypeId>,
                      ret: TypeId,
                      func: Func,
                      deps: &[&str]| {
        let jn = JsName::new(name.to_owned());
        let id = ItemId {
            definition: def,
            instantiation: 0,
        };
        table.insert(jn.clone(), mk_item(name, id, &interns, deps));
        let verified = func
            .into_verified::<PreAbi>(&interns.types)
            .unwrap_or_else(|e| panic!("test fn {name} invalid: {e:?}"));
        funcs.insert(jn.clone(), Ok(verified));
        live.insert(jn);
        item_map.insert(
            id,
            ItemEntry {
                name: name.to_owned(),
                params: Some(args.len()),
                result: Some(ret),
                arguments: args,
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
    };

    // Pure helper `consume_pair(p: BuilderPair) -> u32` reading `p.0`.
    let d_consume = DefinitionId {
        crate_id: 1,
        local_hash: 401,
    };
    {
        let id = ItemId {
            definition: d_consume,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![pair_ty], U32));
        let e = FuncBuilder::ENTRY;
        let p = b.param(pair_ty, o);
        let f0 = b.op(
            e,
            OpKind::Field {
                base: p,
                variant: None,
                field: 0,
            },
            U32,
            o,
        );
        b.terminate(e, RTerm::Return(Some(f0)));
        add_fn(
            "consume_pair",
            d_consume,
            vec![pair_ty],
            U32,
            b.finish(),
            &[],
        );
    }

    // Helper building a component that initializes `BuilderPair { 0, 0 }` either in an SSA
    // `ValueId` (mutated via `BorrowView`+`StoreThrough` OR `SetField`) or a `Cell`, mutates
    // field 0 in-place with reactive param `x`, then passes the mutated pair to `consume_pair`
    // and builds a JSX element `ObjLit`.
    #[derive(Clone, Copy)]
    enum MutKind {
        CellBorrow,
        ValBorrow,
        ValSetField,
    }
    let build_mut_comp = |def: DefinitionId, kind: MutKind| -> Func {
        let id = ItemId {
            definition: def,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32], JS_VAL));
        let e = FuncBuilder::ENTRY;
        let x = b.param(U32, o);
        let z0 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            o,
        );
        let _c0 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(81),
                        instantiation: 0,
                    },
                    link_name: s_c,
                },
                args: vec![z0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            o,
        );
        let init_pair = b.op(
            e,
            OpKind::Aggregate {
                ty: pair_ty,
                variant: 0,
                active_field: None,
                fields: vec![z0, z0],
            },
            pair_ty,
            o,
        );
        let consumed_arg = match kind {
            MutKind::CellBorrow => {
                let cell = b.cell(pair_ty, false, o);
                b.effect(e, OpKind::CellAlloc(cell), o);
                b.effect(e, OpKind::CellStore { cell, v: init_pair }, o);
                let field_ptr = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path: vec![Proj::Field { field: 0, ty: U32 }],
                        mutable: true,
                    },
                    mut_ref_u32,
                    o,
                );
                b.effect(
                    e,
                    OpKind::StoreThrough {
                        ptr: field_ptr,
                        v: x,
                    },
                    o,
                );
                b.op(e, OpKind::CellLoad(cell), pair_ty, o)
            }
            MutKind::ValBorrow => {
                let field_ptr = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Value(init_pair),
                        path: vec![Proj::Field { field: 0, ty: U32 }],
                        mutable: true,
                    },
                    mut_ref_u32,
                    o,
                );
                b.effect(
                    e,
                    OpKind::StoreThrough {
                        ptr: field_ptr,
                        v: x,
                    },
                    o,
                );
                init_pair
            }
            MutKind::ValSetField => {
                b.effect(
                    e,
                    OpKind::SetField {
                        base: init_pair,
                        variant: None,
                        field: 0,
                        v: x,
                    },
                    o,
                );
                init_pair
            }
        };
        let v_out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_consume,
                        instantiation: 0,
                    },
                    link_name: s_consume,
                },
                args: vec![consumed_arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            o,
        );
        let kv = b.op(e, OpKind::Const(ConstTree::Str(s_k_val)), ref_str, o);
        let props = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(82),
                        instantiation: 0,
                    },
                    link_name: s_objlit,
                },
                args: vec![kv, v_out],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_objlit, 82),
            },
            JS_VAL,
            o,
        );
        let u_val = b.op(e, OpKind::Const(ConstTree::Unit), UNIT, o);
        let sym = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(83),
                        instantiation: 0,
                    },
                    link_name: s_init,
                },
                args: vec![u_val],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_init, 83),
            },
            JS_VAL,
            o,
        );
        let null_v = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(84),
                        instantiation: 0,
                    },
                    link_name: s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_null, 84),
            },
            JS_VAL,
            o,
        );
        let k0 = b.op(e, OpKind::Const(ConstTree::Str(s_k_typeof)), ref_str, o);
        let k1 = b.op(e, OpKind::Const(ConstTree::Str(s_k_type)), ref_str, o);
        let v1 = b.op(e, OpKind::Const(ConstTree::Str(s_div)), ref_str, o);
        let k2 = b.op(e, OpKind::Const(ConstTree::Str(s_k_key)), ref_str, o);
        let k3 = b.op(e, OpKind::Const(ConstTree::Str(s_k_ref)), ref_str, o);
        let k4 = b.op(e, OpKind::Const(ConstTree::Str(s_k_props)), ref_str, o);
        let el = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(85),
                        instantiation: 0,
                    },
                    link_name: s_objlit,
                },
                args: vec![k0, sym, k1, v1, k2, null_v, k3, null_v, k4, props],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_objlit, 85),
            },
            JS_VAL,
            o,
        );
        b.terminate(e, RTerm::Return(Some(el)));
        b.finish()
    };

    let d_val_mut = DefinitionId {
        crate_id: 1,
        local_hash: 402,
    };
    let d_cell_mut = DefinitionId {
        crate_id: 1,
        local_hash: 403,
    };
    let d_setfield_mut = DefinitionId {
        crate_id: 1,
        local_hash: 404,
    };
    add_fn(
        "comp_val_mut",
        d_val_mut,
        vec![U32],
        JS_VAL,
        build_mut_comp(d_val_mut, MutKind::ValBorrow),
        &["consume_pair"],
    );
    add_fn(
        "comp_cell_mut",
        d_cell_mut,
        vec![U32],
        JS_VAL,
        build_mut_comp(d_cell_mut, MutKind::CellBorrow),
        &["consume_pair"],
    );
    add_fn(
        "comp_setfield_mut",
        d_setfield_mut,
        vec![U32],
        JS_VAL,
        build_mut_comp(d_setfield_mut, MutKind::ValSetField),
        &["consume_pair"],
    );

    let heap = native_heap_plan();
    let _touched = run(&mut table, &mut funcs, &live, &item_map, &heap);

    let cache_size_of = |name: &str| -> Option<u128> {
        let f = funcs[&JsName::from(name)].as_ref().unwrap();
        let it = table[&JsName::from(name)].jir.interns().unwrap();
        for blk in &f.blocks {
            for op in blk.all_ops() {
                if let Some(sz_v) = crate::opt::memo_slots::is_memo_cache_alloc(op, it) {
                    for b2 in &f.blocks {
                        for o2 in b2.all_ops() {
                            if o2.result == Some(sz_v) {
                                if let OpKind::Const(ConstTree::Scalar { bits, .. }) = o2.kind {
                                    return Some(bits);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    };

    // None of the three components may collapse into a 0-dep constant scope (`c(1)`)!
    // Each must either track the mutated dep (`c(>= 2)`) or decline cleanly (`None`).
    for name in ["comp_val_mut", "comp_cell_mut", "comp_setfield_mut"] {
        let sz = cache_size_of(name);
        assert_ne!(
            sz,
            Some(1),
            "{name}: in-place mutated value/cell must NEVER be memoized as a 0-dep constant (got c(1))"
        );
        assert!(
            sz.is_none_or(|n| n >= 2),
            "expected {name} to track dependency (c(>=2)) or decline, got {sz:?}"
        );
    }
}

// =================================================================================================
// Phase 5.1B: Linker-Driven Direct-DOM Island Classification & Hook Rewriting Tests
// =================================================================================================

#[expect(
    clippy::too_many_lines,
    reason = "shared PreAbi JIR-R fixture builder for Direct-DOM island tests"
)]
mod island_tests {
    use super::*;
    use crate::jir::repr::{RBlockId, ThrowingOpKind};
    use mires_marker_abi::block::Block;

    const REF_STR: TypeId = TypeId(80);
    const STR_TY: TypeId = TypeId(81);

    struct IslandFixture {
        interns: Interns,
        table: BTreeMap<JsName, LinkItem>,
        funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
        live: BTreeSet<JsName>,
        items: ItemIndex,
        next_hash: u64,
        next_ty: u128,
        // Common interned strings/bytes
        s_objlit: StrId,
        s_arrlit: StrId,
        s_propget: StrId,
        s_propset: StrId,
        s_vecarr: StrId,
        s_null: StrId,
        s_erase: StrId,
        s_once: StrId,
        s_callback1: StrId,
        s_typeof: StrId,
        s_type: StrId,
        s_key: StrId,
        s_ref: StrId,
        s_props: StrId,
        s_children: StrId,
        s_provider: StrId,
        s_dispatch_marker: StrId,
        // Runtime ItemIds
        dispatch_id: ItemId,
        run_pure_id: ItemId,
        run_hybrid_id: ItemId,
        rt_id: ItemId,
        reg_raw_id: ItemId,
    }

    impl IslandFixture {
        fn new() -> Self {
            let mut interns = base_interns();
            let plain_js = |id: TypeId| JsFacts::plain(id);
            interns.intern_type(TypeDescriptor {
                id: STR_TY,
                name: None,
                kind: TypeKind::Str,
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
                js: plain_js(STR_TY),
            });
            interns.intern_type(TypeDescriptor {
                id: REF_STR,
                name: None,
                kind: TypeKind::Reference {
                    pointee: STR_TY,
                    mutable: false,
                },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: plain_js(REF_STR),
            });

            let s_objlit = interns.intern_str(HostIntrinsic::ObjLit.section_name());
            let s_arrlit = interns.intern_str(HostIntrinsic::ArrLit.section_name());
            let s_propget = interns.intern_str(HostIntrinsic::PropGet.section_name());
            let s_propset = interns.intern_str(HostIntrinsic::PropSet.section_name());
            let s_vecarr = interns.intern_str(HostIntrinsic::VecArr.section_name());
            let s_null = interns.intern_str(HostIntrinsic::Null.section_name());
            let s_erase = interns.intern_str(HostIntrinsic::Erase.section_name());
            let s_once = interns.intern_str(HostIntrinsic::Once.section_name());
            let s_callback1 = interns.intern_str(HostIntrinsic::Callback1.section_name());
            let s_typeof = interns.intern_str("$$typeof");
            let s_type = interns.intern_str("type");
            let s_key = interns.intern_str("key");
            let s_ref = interns.intern_str("ref");
            let s_props = interns.intern_str("props");
            let s_children = interns.intern_str("children");
            let s_provider = interns.intern_str("Provider");
            let s_dispatch_marker = interns.intern_str("__mires_dom_island_dispatch_v1");

            let mut fx = Self {
                interns,
                table: BTreeMap::new(),
                funcs: BTreeMap::new(),
                live: BTreeSet::new(),
                items: ItemIndex::new(),
                next_hash: 5000,
                next_ty: 500,
                s_objlit,
                s_arrlit,
                s_propget,
                s_propset,
                s_vecarr,
                s_null,
                s_erase,
                s_once,
                s_callback1,
                s_typeof,
                s_type,
                s_key,
                s_ref,
                s_props,
                s_children,
                s_provider,
                s_dispatch_marker,
                dispatch_id: mk_id(9001),
                run_pure_id: mk_id(9002),
                run_hybrid_id: mk_id(9003),
                rt_id: mk_id(9004),
                reg_raw_id: mk_id(9005),
            };
            fx.install_runtime();
            fx
        }

        fn alloc_id(&mut self) -> ItemId {
            let h = self.next_hash;
            self.next_hash += 1;
            mk_id(h)
        }

        fn alloc_closure_ty(&mut self, item: ItemId) -> TypeId {
            let id = TypeId(self.next_ty);
            self.next_ty += 1;
            self.interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Closure {
                    def: item.definition,
                    upvars: Vec::new(),
                    fn_pointer_shim: None,
                },
                layout: LayoutFacts::zst(),
                js: JsFacts::plain(id),
            });
            id
        }

        fn register_closure_item(&mut self, name: &str, ty: TypeId, def: DefinitionId) -> ItemId {
            let item = ItemId {
                definition: def,
                instantiation: ty.0,
            };
            self.items.insert(
                item,
                ItemEntry {
                    name: name.to_owned(),
                    params: Some(1),
                    result: Some(JS_VAL),
                    arguments: vec![ty],
                    caller_location: false,
                    caller_location_def: None,
                    is_core: false,
                    is_zst_closure_receiver: true,
                    standard: None,
                },
            );
            item
        }

        fn add_fn(&mut self, name: &str, id: ItemId, func: Func, refs: &[&str]) {
            let verified = func
                .into_verified::<PreAbi>(&self.interns.types)
                .unwrap_or_else(|e| panic!("fixture fn `{name}` failed PreAbi verify: {e:?}"));
            let js_name = JsName::from(name);
            self.table
                .insert(js_name.clone(), mk_item(name, id, &self.interns, refs));
            self.funcs.insert(js_name.clone(), Ok(verified));
            self.live.insert(js_name);
        }

        fn sync_all_interns(&mut self) {
            for item in self.table.values_mut() {
                item.jir.use_interns(self.interns.clone());
            }
        }

        fn extern_call_bytes(&mut self, module: &str, name: &str) -> mires_object::jir::BytesId {
            self.interns.intern_bytes(&encode_extern(module, name))
        }

        fn extern_get_module_bytes(
            &mut self,
            module: &str,
            name: &str,
        ) -> mires_object::jir::BytesId {
            let encoded = Descriptor {
                op: JsOp::Get {
                    root: MemberRoot::Module(ModuleSpecifier::new(module).unwrap()),
                    return_kind: ReturnKind::Plain,
                },
                name: name.to_owned(),
                slots: BTreeMap::new(),
            }
            .encode();
            let body = encoded
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .unwrap();
            self.interns.intern_bytes(body.as_bytes())
        }

        fn extern_method_bytes(&mut self, name: &str) -> mires_object::jir::BytesId {
            let encoded = Descriptor {
                op: JsOp::Method {
                    root: MemberRoot::Argument,
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                name: name.to_owned(),
                slots: BTreeMap::new(),
            }
            .encode();
            let body = encoded
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .unwrap();
            self.interns.intern_bytes(body.as_bytes())
        }

        fn block_bytes(&mut self, js: &str, slots: usize) -> mires_object::jir::BytesId {
            let encoded = Block {
                text: js.to_owned(),
                slots,
            }
            .encode();
            let body = encoded
                .strip_prefix(mires_marker_abi::block::PREFIX)
                .unwrap();
            self.interns.intern_bytes(body.as_bytes())
        }

        fn emit_marker(
            &self,
            b: &mut FuncBuilder,
            bb: RBlockId,
            section: StrId,
            args: Vec<ValueId>,
            ret_ty: TypeId,
            salt: u64,
        ) -> ValueId {
            let def = synthetic_def(salt);
            b.op(
                bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: def,
                            instantiation: 0,
                        },
                        link_name: section,
                    },
                    args,
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section,
                        def,
                        helpers: Vec::new(),
                    }),
                },
                ret_ty,
                O,
            )
        }

        fn emit_extern(
            b: &mut FuncBuilder,
            bb: RBlockId,
            bytes: mires_object::jir::BytesId,
            link_name: StrId,
            args: Vec<ValueId>,
            ret_ty: Option<TypeId>,
            salt: u64,
        ) -> Option<ValueId> {
            let kind = OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: synthetic_def(salt),
                        instantiation: 0,
                    },
                    link_name,
                },
                args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(bytes)),
            };
            if let Some(ty) = ret_ty {
                Some(b.op(bb, kind, ty, O))
            } else {
                b.effect(bb, kind, O);
                None
            }
        }

        fn emit_direct(
            &self,
            b: &mut FuncBuilder,
            bb: RBlockId,
            item: ItemId,
            link_name: StrId,
            args: Vec<ValueId>,
            ret_ty: TypeId,
        ) -> ValueId {
            b.op(
                bb,
                OpKind::Call {
                    callee: RCallee::Direct { item, link_name },
                    args,
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                ret_ty,
                O,
            )
        }

        fn emit_react_el(
            &mut self,
            b: &mut FuncBuilder,
            bb: RBlockId,
            el_type: ValueId,
            props: ValueId,
        ) -> ValueId {
            let null_v = self.emit_marker(b, bb, self.s_null, vec![], JS_VAL, 701);
            let k_typeof = b.op(bb, OpKind::Const(ConstTree::Str(self.s_typeof)), REF_STR, O);
            let k_type = b.op(bb, OpKind::Const(ConstTree::Str(self.s_type)), REF_STR, O);
            let k_key = b.op(bb, OpKind::Const(ConstTree::Str(self.s_key)), REF_STR, O);
            let k_ref = b.op(bb, OpKind::Const(ConstTree::Str(self.s_ref)), REF_STR, O);
            let k_props = b.op(bb, OpKind::Const(ConstTree::Str(self.s_props)), REF_STR, O);
            self.emit_marker(
                b,
                bb,
                self.s_objlit,
                vec![
                    k_typeof, null_v, k_type, el_type, k_key, null_v, k_ref, null_v, k_props, props,
                ],
                JS_VAL,
                702,
            )
        }

        fn emit_host_el(
            &mut self,
            b: &mut FuncBuilder,
            bb: RBlockId,
            tag: &str,
            children: Option<ValueId>,
        ) -> ValueId {
            let s_tag = self.interns.intern_str(tag);
            let tag_str = b.op(bb, OpKind::Const(ConstTree::Str(s_tag)), REF_STR, O);
            let erased_tag = self.emit_marker(b, bb, self.s_erase, vec![tag_str], JS_VAL, 703);
            let props = if let Some(ch) = children {
                let k_ch = b.op(
                    bb,
                    OpKind::Const(ConstTree::Str(self.s_children)),
                    REF_STR,
                    O,
                );
                self.emit_marker(b, bb, self.s_objlit, vec![k_ch, ch], JS_VAL, 704)
            } else {
                self.emit_marker(b, bb, self.s_objlit, vec![], JS_VAL, 705)
            };
            self.emit_react_el(b, bb, erased_tag, props)
        }

        /// Adds an exported wrapper calling `dom_island_dispatch(raw_props, body_fn, 0)` where
        /// `body_fn` is wrapped in either `Once(Callback1(body_clos))` or direct `Callback1`.
        fn add_exported_root(
            &mut self,
            export_name: &str,
            body_name: &str,
            body_id: ItemId,
            use_once: bool,
        ) {
            let s_body = self.interns.intern_str(body_name);
            let s_dispatch = self.interns.intern_str("rt_dispatch");

            // Forwarding Callback1 closure `cb_clos(raw_props) -> body_name(raw_props)`
            let cb_name = format!("{export_name}__cb");
            let cb_seed = self.alloc_id();
            let cb_ty = self.alloc_closure_ty(cb_seed);
            let cb_id = self.register_closure_item(&cb_name, cb_ty, cb_seed.definition);
            {
                let mut b = FuncBuilder::new(
                    cb_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 2,
                            ..AbiSignature::default()
                        },
                        arguments: vec![cb_ty, JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let _env = b.param(cb_ty, O);
                let raw_props = b.param(JS_VAL, O);
                let res = self.emit_direct(&mut b, e, body_id, s_body, vec![raw_props], JS_VAL);
                b.terminate(e, RTerm::Return(Some(res)));
                let f = b.finish();
                self.add_fn(&cb_name, cb_id, f, &[body_name]);
            }

            let export_id = self.alloc_id();
            if use_once {
                let once_name = format!("{export_name}__once");
                let once_seed = self.alloc_id();
                let once_ty = self.alloc_closure_ty(once_seed);
                let once_id = self.register_closure_item(&once_name, once_ty, once_seed.definition);
                {
                    let mut b = FuncBuilder::new(
                        once_id,
                        Signature {
                            abi: AbiSignature {
                                parameters: 1,
                                ..AbiSignature::default()
                            },
                            arguments: vec![once_ty],
                            result: JS_VAL,
                        },
                    );
                    let e = FuncBuilder::ENTRY;
                    let _env = b.param(once_ty, O);
                    let clos_v = b.op(e, OpKind::Const(ConstTree::Unit), cb_ty, O);
                    let js_fn =
                        self.emit_marker(&mut b, e, self.s_callback1, vec![clos_v], JS_VAL, 710);
                    b.terminate(e, RTerm::Return(Some(js_fn)));
                    let f = b.finish();
                    self.add_fn(&once_name, once_id, f, &[&cb_name]);
                }

                let mut b = FuncBuilder::new(
                    export_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let raw_props = b.param(JS_VAL, O);
                let once_v = b.op(e, OpKind::Const(ConstTree::Unit), once_ty, O);
                let body_fn = self.emit_marker(&mut b, e, self.s_once, vec![once_v], JS_VAL, 711);
                let mode0 = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                    U32,
                    O,
                );
                let res = self.emit_direct(
                    &mut b,
                    e,
                    self.dispatch_id,
                    s_dispatch,
                    vec![raw_props, body_fn, mode0],
                    JS_VAL,
                );
                b.terminate(e, RTerm::Return(Some(res)));
                let f = b.finish();
                self.add_fn(export_name, export_id, f, &["rt_dispatch", &once_name]);
            } else {
                let mut b = FuncBuilder::new(
                    export_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let raw_props = b.param(JS_VAL, O);
                let clos_v = b.op(e, OpKind::Const(ConstTree::Unit), cb_ty, O);
                let body_fn =
                    self.emit_marker(&mut b, e, self.s_callback1, vec![clos_v], JS_VAL, 712);
                let mode0 = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                    U32,
                    O,
                );
                let res = self.emit_direct(
                    &mut b,
                    e,
                    self.dispatch_id,
                    s_dispatch,
                    vec![raw_props, body_fn, mode0],
                    JS_VAL,
                );
                b.terminate(e, RTerm::Return(Some(res)));
                let f = b.finish();
                self.add_fn(export_name, export_id, f, &["rt_dispatch", &cb_name]);
            }
        }

        /// Registers an internal component via `Once(once_fn)` calling `register_component_raw`
        /// and returns `(once_ty, once_fn_name)` so parent components can reference it via `Once`.
        fn add_registered_child(
            &mut self,
            child_name: &str,
            child_body_id: ItemId,
        ) -> (TypeId, String) {
            let s_child = self.interns.intern_str(child_name);
            let s_reg_raw = self.interns.intern_str("rt_reg_raw");
            let s_disp = self.interns.intern_str(child_name);

            let cb_name = format!("{child_name}__cb");
            let cb_seed = self.alloc_id();
            let cb_ty = self.alloc_closure_ty(cb_seed);
            let cb_id = self.register_closure_item(&cb_name, cb_ty, cb_seed.definition);
            {
                let mut b = FuncBuilder::new(
                    cb_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 2,
                            ..AbiSignature::default()
                        },
                        arguments: vec![cb_ty, JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let _env = b.param(cb_ty, O);
                let raw_props = b.param(JS_VAL, O);
                let res =
                    self.emit_direct(&mut b, e, child_body_id, s_child, vec![raw_props], JS_VAL);
                b.terminate(e, RTerm::Return(Some(res)));
                let f = b.finish();
                self.add_fn(&cb_name, cb_id, f, &[child_name]);
            }

            let once_name = format!("{child_name}__once");
            let once_seed = self.alloc_id();
            let once_ty = self.alloc_closure_ty(once_seed);
            let once_id = self.register_closure_item(&once_name, once_ty, once_seed.definition);
            {
                let mut b = FuncBuilder::new(
                    once_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 1,
                            ..AbiSignature::default()
                        },
                        arguments: vec![once_ty],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let _env = b.param(once_ty, O);
                let clos_v = b.op(e, OpKind::Const(ConstTree::Unit), cb_ty, O);
                let js_fn =
                    self.emit_marker(&mut b, e, self.s_callback1, vec![clos_v], JS_VAL, 720);
                let n1 = b.op(e, OpKind::Const(ConstTree::Str(s_disp)), REF_STR, O);
                let n2 = b.op(e, OpKind::Const(ConstTree::Str(s_disp)), REF_STR, O);
                let reg = self.emit_direct(
                    &mut b,
                    e,
                    self.reg_raw_id,
                    s_reg_raw,
                    vec![js_fn, n1, n2],
                    JS_VAL,
                );
                b.terminate(e, RTerm::Return(Some(reg)));
                let f = b.finish();
                self.add_fn(&once_name, once_id, f, &["rt_reg_raw", &cb_name]);
            }
            (once_ty, once_name)
        }

        fn install_runtime(&mut self) {
            let s_rt = self.interns.intern_str("rt_singleton");
            let s_shell = self.interns.intern_str("rt_shell_helper");
            let s_pure = self.interns.intern_str("rt_run_pure");
            let s_hybrid = self.interns.intern_str("rt_run_hybrid");
            let s_use_ref = self.interns.intern_str("useRef");
            let s_use_state = self.interns.intern_str("useState");
            let s_call = self.interns.intern_str("call");
            let b_use_ref = self.extern_call_bytes("react", "useRef");
            let b_use_state = self.extern_call_bytes("react", "useState");
            let b_call = self.extern_method_bytes("call");
            let b_reg_block = self.block_bytes(
                "((fn,name,id)=>{fn.displayName=name;globalThis.__miresRefreshRegister(fn,id);return fn})",
                3,
            );

            // 1. `rt_singleton() -> JsValue`
            {
                let mut b = FuncBuilder::new(
                    self.rt_id,
                    Signature {
                        abi: AbiSignature::default(),
                        arguments: vec![],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let obj = self.emit_marker(&mut b, e, self.s_objlit, vec![], JS_VAL, 730);
                b.terminate(e, RTerm::Return(Some(obj)));
                let f = b.finish();
                self.add_fn("rt_singleton", self.rt_id, f, &[]);
            }

            // 2. `rt_shell_helper(raw_props, render_fn) -> Element` calling React hooks that MUST
            //    NOT be rewritten because it is reachable from `rt_run_pure` / `rt_run_hybrid`!
            let shell_id = self.alloc_id();
            {
                let mut b = FuncBuilder::new(
                    shell_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 2,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL, JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let p0 = b.param(JS_VAL, O);
                let _p1 = b.param(JS_VAL, O);
                let null_v = self.emit_marker(&mut b, e, self.s_null, vec![], JS_VAL, 731);
                let _r = Self::emit_extern(
                    &mut b,
                    e,
                    b_use_ref,
                    s_use_ref,
                    vec![null_v],
                    Some(JS_VAL),
                    732,
                );
                let _st = Self::emit_extern(
                    &mut b,
                    e,
                    b_use_state,
                    s_use_state,
                    vec![p0],
                    Some(JS_VAL),
                    733,
                );
                b.terminate(e, RTerm::Return(Some(p0)));
                let f = b.finish();
                self.add_fn("rt_shell_helper", shell_id, f, &[]);
            }

            // 3. `rt_run_pure(raw_props, render_fn) -> Element`
            {
                let mut b = FuncBuilder::new(
                    self.run_pure_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 2,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL, JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let p0 = b.param(JS_VAL, O);
                let p1 = b.param(JS_VAL, O);
                let res = self.emit_direct(&mut b, e, shell_id, s_shell, vec![p0, p1], JS_VAL);
                b.terminate(e, RTerm::Return(Some(res)));
                let f = b.finish();
                self.add_fn("rt_run_pure", self.run_pure_id, f, &["rt_shell_helper"]);
            }

            // 4. `rt_run_hybrid(raw_props, render_fn) -> Element`
            {
                let mut b = FuncBuilder::new(
                    self.run_hybrid_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 2,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL, JS_VAL],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let p0 = b.param(JS_VAL, O);
                let p1 = b.param(JS_VAL, O);
                let res = self.emit_direct(&mut b, e, shell_id, s_shell, vec![p0, p1], JS_VAL);
                b.terminate(e, RTerm::Return(Some(res)));
                let f = b.finish();
                self.add_fn("rt_run_hybrid", self.run_hybrid_id, f, &["rt_shell_helper"]);
            }

            // 5. `rt_dispatch(raw_props, render_fn, mode: u32) -> Element`
            {
                let mut b = FuncBuilder::new(
                    self.dispatch_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 3,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL, JS_VAL, U32],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let raw_props = b.param(JS_VAL, O);
                let render_fn = b.param(JS_VAL, O);
                let mode = b.param(U32, O);
                let b1 = b.block();
                let b2 = b.block();
                let b3 = b.block();
                let bdef = b.block();
                b.terminate(
                    e,
                    RTerm::Switch {
                        scrut: mode,
                        scrut_ty: U32,
                        cases: vec![
                            SwitchCase {
                                value: 1,
                                target: BlockTarget {
                                    block: b1,
                                    args: vec![],
                                },
                            },
                            SwitchCase {
                                value: 2,
                                target: BlockTarget {
                                    block: b2,
                                    args: vec![],
                                },
                            },
                            SwitchCase {
                                value: 3,
                                target: BlockTarget {
                                    block: b3,
                                    args: vec![],
                                },
                            },
                        ],
                        default: BlockTarget {
                            block: bdef,
                            args: vec![],
                        },
                    },
                );
                let r1 = self.emit_direct(
                    &mut b,
                    b1,
                    self.run_pure_id,
                    s_pure,
                    vec![raw_props, render_fn],
                    JS_VAL,
                );
                b.terminate(b1, RTerm::Return(Some(r1)));

                let r2 = self.emit_direct(
                    &mut b,
                    b2,
                    self.run_hybrid_id,
                    s_hybrid,
                    vec![raw_props, render_fn],
                    JS_VAL,
                );
                b.terminate(b2, RTerm::Return(Some(r2)));

                let rt = self.emit_direct(&mut b, b3, self.rt_id, s_rt, vec![], JS_VAL);
                let k_mark = b.op(
                    b3,
                    OpKind::Const(ConstTree::Str(self.s_dispatch_marker)),
                    REF_STR,
                    O,
                );
                let r3 =
                    self.emit_marker(&mut b, b3, self.s_propget, vec![rt, k_mark], JS_VAL, 734);
                b.terminate(b3, RTerm::Return(Some(r3)));

                let null_v = self.emit_marker(&mut b, bdef, self.s_null, vec![], JS_VAL, 735);
                let rdef = Self::emit_extern(
                    &mut b,
                    bdef,
                    b_call,
                    s_call,
                    vec![render_fn, null_v, raw_props],
                    Some(JS_VAL),
                    736,
                )
                .unwrap();
                b.terminate(bdef, RTerm::Return(Some(rdef)));

                let f = b.finish();
                self.add_fn(
                    "rt_dispatch",
                    self.dispatch_id,
                    f,
                    &["rt_run_pure", "rt_run_hybrid", "rt_singleton"],
                );
            }

            // 6. `rt_reg_raw(func: JsValue, name: &str, refresh_id: &str) -> JsValue`
            {
                let mut b = FuncBuilder::new(
                    self.reg_raw_id,
                    Signature {
                        abi: AbiSignature {
                            parameters: 3,
                            ..AbiSignature::default()
                        },
                        arguments: vec![JS_VAL, REF_STR, REF_STR],
                        result: JS_VAL,
                    },
                );
                let e = FuncBuilder::ENTRY;
                let fn_v = b.param(JS_VAL, O);
                let name_v = b.param(REF_STR, O);
                let id_v = b.param(REF_STR, O);
                let s_blk = self.interns.intern_str("reg_block");
                let res = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: synthetic_def(737),
                                instantiation: 0,
                            },
                            link_name: s_blk,
                        },
                        args: vec![fn_v, name_v, id_v],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Block(b_reg_block)),
                    },
                    JS_VAL,
                    O,
                );
                b.terminate(e, RTerm::Return(Some(res)));
                let f = b.finish();
                self.add_fn("rt_reg_raw", self.reg_raw_id, f, &[]);
            }
        }

        fn run_island(&mut self) -> BTreeSet<JsName> {
            self.sync_all_interns();
            let facts =
                analysis::analyze_program(&self.table, &self.funcs, &self.live, &self.items);
            island::run(
                &mut self.table,
                &mut self.funcs,
                &self.live,
                &self.items,
                &facts,
            )
        }

        fn direct_callees_of(&self, fn_name: &str) -> Vec<(String, usize)> {
            let f = self.funcs[&JsName::from(fn_name)].as_ref().unwrap();
            let it = self.table[&JsName::from(fn_name)].jir.interns().unwrap();
            let mut out = Vec::new();
            for blk in &f.blocks {
                for op in blk.all_ops() {
                    if let OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        semantic: CallSemantic::Ordinary,
                        ..
                    } = &op.kind
                    {
                        if let Some(s) = it.str(*link_name) {
                            out.push((s.to_owned(), args.len()));
                        }
                    }
                }
            }
            out
        }

        fn rt_method_calls_of(&self, fn_name: &str) -> BTreeSet<String> {
            let f = self.funcs[&JsName::from(fn_name)].as_ref().unwrap();
            let it = self.table[&JsName::from(fn_name)].jir.interns().unwrap();
            let rt_val = f.blocks[RBlockId(0)].plain_ops.first().and_then(|op| {
                if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } = &op.kind
                {
                    (it.str(*link_name) == Some("rt_singleton"))
                        .then_some(op.result)
                        .flatten()
                } else {
                    None
                }
            });
            let mut out = BTreeSet::new();
            for blk in &f.blocks {
                for op in blk.all_ops() {
                    if let Some(m) = super::callbacks::js_arg_method_name(op, it) {
                        if let OpKind::Call { args, .. } = &op.kind {
                            if rt_val.is_some() && args.first().copied() == rt_val {
                                out.insert(m);
                            }
                        }
                    }
                }
            }
            out
        }

        fn has_dom_child_tag(&self, fn_name: &str) -> bool {
            let f = self.funcs[&JsName::from(fn_name)].as_ref().unwrap();
            let it = self.table[&JsName::from(fn_name)].jir.interns().unwrap();
            let du = build_defs_and_uses(f);
            for blk in &f.blocks {
                for op in blk.all_ops() {
                    if call_host_intrinsic(op, it) == Some(HostIntrinsic::PropSet) {
                        if let OpKind::Call { args, .. } = &op.kind {
                            if args.len() == 3
                                && super::callbacks::static_str_of(f, it, &du.defs, args[1])
                                    .as_deref()
                                    == Some("__mires_dom")
                                && const_u32_val(f, &it.types, &du.defs, args[2]) == Some(1)
                            {
                                return true;
                            }
                        }
                    }
                }
            }
            false
        }

        fn has_active_branch(&self, fn_name: &str) -> bool {
            let f = self.funcs[&JsName::from(fn_name)].as_ref().unwrap();
            let it = self.table[&JsName::from(fn_name)].jir.interns().unwrap();
            let du = build_defs_and_uses(f);
            let mut saw_prop_a = false;
            let mut saw_truthy = false;
            for blk in &f.blocks {
                for op in blk.all_ops() {
                    match call_host_intrinsic(op, it) {
                        Some(HostIntrinsic::PropGet) => {
                            if let OpKind::Call { args, .. } = &op.kind {
                                if args.len() == 2
                                    && super::callbacks::static_str_of(f, it, &du.defs, args[1])
                                        .as_deref()
                                        == Some("a")
                                {
                                    saw_prop_a = true;
                                }
                            }
                        }
                        Some(HostIntrinsic::Truthy) => saw_truthy = true,
                        _ => {}
                    }
                }
            }
            saw_prop_a && saw_truthy
        }
    }

    #[test]
    fn island_pure_dom_rewrites_dispatch_custom_hook_dom_child_and_skips_runtime() {
        let mut fx = IslandFixture::new();
        let b_us = fx.extern_call_bytes("react", "useState");
        let b_ur = fx.extern_call_bytes("react", "useReducer");
        let b_uf = fx.extern_call_bytes("react", "useRef");
        let b_um = fx.extern_call_bytes("react", "useMemo");
        let b_ue = fx.extern_call_bytes("react", "useEffect");
        let b_ul = fx.extern_call_bytes("react", "useLayoutEffect");
        let b_ui = fx.extern_call_bytes("react", "useId");
        let b_c = fx.extern_call_bytes("react/compiler-runtime", "c");
        let s_hook = fx.interns.intern_str("hook");
        let s_custom = fx.interns.intern_str("use_counter_hook");

        // 1. Custom hook calling useState + useMemo
        let custom_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                custom_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let init = b.param(JS_VAL, O);
            let st =
                IslandFixture::emit_extern(&mut b, e, b_us, s_hook, vec![init], Some(JS_VAL), 801)
                    .unwrap();
            let memo = IslandFixture::emit_extern(
                &mut b,
                e,
                b_um,
                s_hook,
                vec![st, init],
                Some(JS_VAL),
                802,
            )
            .unwrap();
            b.terminate(e, RTerm::Return(Some(memo)));
            let f = b.finish();
            fx.add_fn("use_counter_hook", custom_id, f, &[]);
        }

        // 2. Internal stateful child component `child_body` calling useState + rendering <div>
        let child_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                child_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(JS_VAL, O);
            let _st =
                IslandFixture::emit_extern(&mut b, e, b_us, s_hook, vec![p], Some(JS_VAL), 803);
            let div = fx.emit_host_el(&mut b, e, "div", None);
            b.terminate(e, RTerm::Return(Some(div)));
            let f = b.finish();
            fx.add_fn("child_body", child_id, f, &[]);
        }
        let (child_once_ty, child_once_name) = fx.add_registered_child("child_body", child_id);

        // 3. Root `pure_body` calling custom hook + useReducer/useRef/useEffect/useLayoutEffect/useId/c(4)
        //    and rendering `<section><ChildComp /></section>`.
        let root_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                root_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let raw_props = b.param(JS_VAL, O);
            let n4 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 4,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let _cache =
                IslandFixture::emit_extern(&mut b, e, b_c, s_hook, vec![n4], Some(JS_VAL), 804);
            let _ch = fx.emit_direct(&mut b, e, custom_id, s_custom, vec![raw_props], JS_VAL);
            let _ur = IslandFixture::emit_extern(
                &mut b,
                e,
                b_ur,
                s_hook,
                vec![raw_props, raw_props, raw_props],
                Some(JS_VAL),
                805,
            );
            let _uf = IslandFixture::emit_extern(
                &mut b,
                e,
                b_uf,
                s_hook,
                vec![raw_props],
                Some(JS_VAL),
                806,
            );
            IslandFixture::emit_extern(
                &mut b,
                e,
                b_ue,
                s_hook,
                vec![raw_props, raw_props],
                None,
                807,
            );
            IslandFixture::emit_extern(
                &mut b,
                e,
                b_ul,
                s_hook,
                vec![raw_props, raw_props],
                None,
                808,
            );
            let _ui =
                IslandFixture::emit_extern(&mut b, e, b_ui, s_hook, vec![], Some(JS_VAL), 809);

            let once_v = b.op(e, OpKind::Const(ConstTree::Unit), child_once_ty, O);
            let child_comp = fx.emit_marker(&mut b, e, fx.s_once, vec![once_v], JS_VAL, 810);
            let empty_props = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 811);
            let child_el = fx.emit_react_el(&mut b, e, child_comp, empty_props);
            let section = fx.emit_host_el(&mut b, e, "section", Some(child_el));
            b.terminate(e, RTerm::Return(Some(section)));
            let f = b.finish();
            fx.add_fn(
                "pure_body",
                root_id,
                f,
                &["use_counter_hook", &child_once_name],
            );
        }

        fx.add_exported_root("export_pure", "pure_body", root_id, true);

        let touched = fx.run_island();
        assert!(touched.contains(&JsName::from("export_pure")));
        assert!(touched.contains(&JsName::from("pure_body")));
        assert!(touched.contains(&JsName::from("use_counter_hook")));
        assert!(touched.contains(&JsName::from("child_body")));
        assert!(touched.contains(&JsName::from(child_once_name.as_str())));

        // 1. Exported wrapper calls `rt_run_pure(raw_props, body_fn)`.
        assert_eq!(
            fx.direct_callees_of("export_pure"),
            vec![("rt_run_pure".to_owned(), 2)]
        );
        assert!(fx.table[&JsName::from("export_pure")]
            .refs
            .contains(&JsName::from("rt_run_pure")));

        // 2. Internal child registration got `PropSet(fn, "__mires_dom", 1_u32)`.
        assert!(fx.has_dom_child_tag(&child_once_name));

        // 3. Root, custom hook, and DomChild all got `rt.a` branches + `rt.<method>` dispatches.
        assert!(fx.has_active_branch("pure_body"));
        assert!(fx.has_active_branch("use_counter_hook"));
        assert!(fx.has_active_branch("child_body"));
        assert_eq!(
            fx.rt_method_calls_of("pure_body"),
            BTreeSet::from([
                "c".to_owned(),
                "ue".to_owned(),
                "uf".to_owned(),
                "ui".to_owned(),
                "ul".to_owned(),
                "ur".to_owned(),
            ])
        );
        assert_eq!(
            fx.rt_method_calls_of("use_counter_hook"),
            BTreeSet::from(["um".to_owned(), "us".to_owned()])
        );
        assert_eq!(
            fx.rt_method_calls_of("child_body"),
            BTreeSet::from(["us".to_owned()])
        );
        assert!(fx.table[&JsName::from("pure_body")]
            .refs
            .contains(&JsName::from("rt_singleton")));

        // 4. Runtime internals MUST NOT be rewritten!
        for rt_fn in [
            "rt_dispatch",
            "rt_run_pure",
            "rt_run_hybrid",
            "rt_shell_helper",
            "rt_singleton",
            "rt_reg_raw",
        ] {
            assert!(
                !touched.contains(&JsName::from(rt_fn)),
                "runtime function `{rt_fn}` must never be touched"
            );
            assert!(
                !fx.has_active_branch(rt_fn),
                "runtime function `{rt_fn}` must never have hooks rewritten"
            );
        }
    }

    #[test]
    fn island_hybrid_dom_for_portal_safe_shell_and_vdom_for_thin_extern_wrapper() {
        let mut fx = IslandFixture::new();
        let b_badge = fx.extern_get_module_bytes("react-memo-host", "HostBadge");
        let b_push = fx.extern_method_bytes("push");
        let b_us = fx.extern_call_bytes("react", "useState");
        let s_ext = fx.interns.intern_str("ext");

        // 1. Meaningful HybridDom shell: `<section><output/><button/><button/><ul>{badges}</ul></section>`
        //    with direct Callback1 (no Once) to test both wrapper shapes!
        let hybrid_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                hybrid_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let raw_props = b.param(JS_VAL, O);
            let _st = IslandFixture::emit_extern(
                &mut b,
                e,
                b_us,
                s_ext,
                vec![raw_props],
                Some(JS_VAL),
                820,
            );

            // Build `badges = []; badges.push(<HostBadge />);`
            let badges = fx.emit_marker(&mut b, e, fx.s_arrlit, vec![], JS_VAL, 821);
            let badge_comp =
                IslandFixture::emit_extern(&mut b, e, b_badge, s_ext, vec![], Some(JS_VAL), 822)
                    .unwrap();
            let badge_props = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 823);
            let badge_el = fx.emit_react_el(&mut b, e, badge_comp, badge_props);
            IslandFixture::emit_extern(&mut b, e, b_push, s_ext, vec![badges, badge_el], None, 824);

            let ul = fx.emit_host_el(&mut b, e, "ul", Some(badges));
            let out = fx.emit_host_el(&mut b, e, "output", None);
            let btn1 = fx.emit_host_el(&mut b, e, "button", None);
            let btn2 = fx.emit_host_el(&mut b, e, "button", None);
            let section_children = fx.emit_marker(
                &mut b,
                e,
                fx.s_arrlit,
                vec![out, btn1, btn2, ul],
                JS_VAL,
                825,
            );
            let section = fx.emit_host_el(&mut b, e, "section", Some(section_children));
            b.terminate(e, RTerm::Return(Some(section)));
            let f = b.finish();
            fx.add_fn("hybrid_body", hybrid_id, f, &[]);
        }
        fx.add_exported_root("export_hybrid", "hybrid_body", hybrid_id, false);

        // 2. Thin extern wrapper `<div><HostBadge /></div>` (only 1 host element, no keyed list) -> VdomOnly!
        let thin_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                thin_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _raw_props = b.param(JS_VAL, O);
            let badge_comp =
                IslandFixture::emit_extern(&mut b, e, b_badge, s_ext, vec![], Some(JS_VAL), 826)
                    .unwrap();
            let badge_props = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 827);
            let badge_el = fx.emit_react_el(&mut b, e, badge_comp, badge_props);
            let div = fx.emit_host_el(&mut b, e, "div", Some(badge_el));
            b.terminate(e, RTerm::Return(Some(div)));
            let f = b.finish();
            fx.add_fn("thin_body", thin_id, f, &[]);
        }
        fx.add_exported_root("export_thin", "thin_body", thin_id, true);

        let _touched = fx.run_island();

        assert_eq!(
            fx.direct_callees_of("export_hybrid"),
            vec![("rt_run_hybrid".to_owned(), 2)]
        );
        assert!(fx.has_active_branch("hybrid_body"));
        assert_eq!(
            fx.rt_method_calls_of("hybrid_body"),
            BTreeSet::from(["us".to_owned()])
        );

        assert_eq!(
            fx.direct_callees_of("export_thin"),
            vec![("thin_body".to_owned(), 1)]
        );
    }

    #[test]
    fn island_vdom_only_negative_cases_and_context_provider_positive() {
        let mut fx = IslandFixture::new();
        let b_sync_ext = fx.extern_call_bytes("react", "useSyncExternalStore");
        let b_use_ctx = fx.extern_call_bytes("react", "useContext");
        let b_create_portal = fx.extern_call_bytes("react-dom", "createPortal");
        let b_grid = fx.extern_get_module_bytes("@bench/widgets", "Grid");
        let b_suspense = fx.extern_get_module_bytes("react", "Suspense");
        let b_err_cls = fx.block_bytes(
            "class MiresErrorBoundary { static getDerivedStateFromError(e){return {e}} componentDidCatch(){} }",
            0,
        );
        let s_ext = fx.interns.intern_str("ext");

        // Case 1: Unsupported hook (`useSyncExternalStore`) -> VdomOnly (direct body call)
        let unsup_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                unsup_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(JS_VAL, O);
            let _v = IslandFixture::emit_extern(
                &mut b,
                e,
                b_sync_ext,
                s_ext,
                vec![p, p],
                Some(JS_VAL),
                830,
            );
            let div = fx.emit_host_el(&mut b, e, "div", None);
            b.terminate(e, RTerm::Return(Some(div)));
            let f = b.finish();
            fx.add_fn("unsup_hook_body", unsup_id, f, &[]);
        }
        fx.add_exported_root("export_unsup_hook", "unsup_hook_body", unsup_id, true);

        // Case 2: Explicit `react-dom::createPortal` -> VdomOnly
        let portal_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                portal_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let p = b.param(JS_VAL, O);
            let div = fx.emit_host_el(&mut b, e, "div", None);
            let port = IslandFixture::emit_extern(
                &mut b,
                e,
                b_create_portal,
                s_ext,
                vec![div, p],
                Some(JS_VAL),
                831,
            )
            .unwrap();
            b.terminate(e, RTerm::Return(Some(port)));
            let f = b.finish();
            fx.add_fn("user_portal_body", portal_id, f, &[]);
        }
        fx.add_exported_root("export_user_portal", "user_portal_body", portal_id, true);

        // Case 3: Unresolved external `useContext` (no Provider in root) -> VdomOnly
        let ext_ctx_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                ext_ctx_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let ctx = b.param(JS_VAL, O);
            let _v = IslandFixture::emit_extern(
                &mut b,
                e,
                b_use_ctx,
                s_ext,
                vec![ctx],
                Some(JS_VAL),
                832,
            );
            let div = fx.emit_host_el(&mut b, e, "div", None);
            b.terminate(e, RTerm::Return(Some(div)));
            let f = b.finish();
            fx.add_fn("ext_ctx_body", ext_ctx_id, f, &[]);
        }
        fx.add_exported_root("export_ext_ctx", "ext_ctx_body", ext_ctx_id, true);

        // Case 4: `ContextConsumers`: root provides Context via real `ctx.Provider || ctx` phi
        //         and renders internal child `themed_row` calling `useContext` -> PureDom + DomChild!
        let themed_row_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                themed_row_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let ctx = b.param(JS_VAL, O);
            let _v = IslandFixture::emit_extern(
                &mut b,
                e,
                b_use_ctx,
                s_ext,
                vec![ctx],
                Some(JS_VAL),
                833,
            );
            let span = fx.emit_host_el(&mut b, e, "span", None);
            b.terminate(e, RTerm::Return(Some(span)));
            let f = b.finish();
            fx.add_fn("themed_row_body", themed_row_id, f, &[]);
        }
        let (themed_once_ty, themed_once_name) =
            fx.add_registered_child("themed_row_body", themed_row_id);

        let ctx_root_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                ctx_root_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let ctx = b.param(JS_VAL, O);
            let k_prov = b.op(e, OpKind::Const(ConstTree::Str(fx.s_provider)), REF_STR, O);
            let prov = fx.emit_marker(&mut b, e, fx.s_propget, vec![ctx, k_prov], JS_VAL, 834);
            let flag = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                BOOL,
                O,
            );
            let join_bb = b.block();
            let prov_type = b.block_param(join_bb, JS_VAL, O);
            b.terminate(
                e,
                RTerm::Switch {
                    scrut: flag,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget {
                            block: join_bb,
                            args: vec![prov],
                        },
                    }],
                    default: BlockTarget {
                        block: join_bb,
                        args: vec![ctx],
                    },
                },
            );
            let once_v = b.op(join_bb, OpKind::Const(ConstTree::Unit), themed_once_ty, O);
            let child_comp = fx.emit_marker(&mut b, join_bb, fx.s_once, vec![once_v], JS_VAL, 835);
            let empty_p = fx.emit_marker(&mut b, join_bb, fx.s_objlit, vec![], JS_VAL, 836);
            let child_el = fx.emit_react_el(&mut b, join_bb, child_comp, empty_p);
            let k_ch = b.op(
                join_bb,
                OpKind::Const(ConstTree::Str(fx.s_children)),
                REF_STR,
                O,
            );
            let prov_props = fx.emit_marker(
                &mut b,
                join_bb,
                fx.s_objlit,
                vec![k_ch, child_el],
                JS_VAL,
                837,
            );
            let prov_el = fx.emit_react_el(&mut b, join_bb, prov_type, prov_props);
            let section = fx.emit_host_el(&mut b, join_bb, "section", Some(prov_el));
            b.terminate(join_bb, RTerm::Return(Some(section)));
            let f = b.finish();
            fx.add_fn("ctx_consumers_body", ctx_root_id, f, &[&themed_once_name]);
        }
        fx.add_exported_root(
            "export_ctx_consumers",
            "ctx_consumers_body",
            ctx_root_id,
            true,
        );

        // Case 5: Foreign component with sibling elements (`<section><output/><Grid/></section>`) -> VdomOnly!
        let sibling_foreign_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                sibling_foreign_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _p = b.param(JS_VAL, O);
            let out = fx.emit_host_el(&mut b, e, "output", None);
            let btn = fx.emit_host_el(&mut b, e, "button", None);
            let grid_comp =
                IslandFixture::emit_extern(&mut b, e, b_grid, s_ext, vec![], Some(JS_VAL), 838)
                    .unwrap();
            let gp = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 839);
            let grid_el = fx.emit_react_el(&mut b, e, grid_comp, gp);
            let arr = fx.emit_marker(&mut b, e, fx.s_arrlit, vec![out, btn, grid_el], JS_VAL, 840);
            let section = fx.emit_host_el(&mut b, e, "section", Some(arr));
            b.terminate(e, RTerm::Return(Some(section)));
            let f = b.finish();
            fx.add_fn("sibling_foreign_body", sibling_foreign_id, f, &[]);
        }
        fx.add_exported_root(
            "export_sibling_foreign",
            "sibling_foreign_body",
            sibling_foreign_id,
            true,
        );

        // Case 6: ErrorBoundary & Suspense -> VdomOnly even as sole child of host element!
        let eb_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                eb_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _p = b.param(JS_VAL, O);
            let eb_cls = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: synthetic_def(841),
                            instantiation: 0,
                        },
                        link_name: s_ext,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Block(b_err_cls)),
                },
                JS_VAL,
                O,
            );
            let ep = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 842);
            let eb_el = fx.emit_react_el(&mut b, e, eb_cls, ep);
            let s1 = fx.emit_host_el(&mut b, e, "div", None);
            let s2 = fx.emit_host_el(&mut b, e, "span", None);
            let s3 = fx.emit_host_el(&mut b, e, "p", Some(eb_el));
            let arr = fx.emit_marker(&mut b, e, fx.s_arrlit, vec![s1, s2, s3], JS_VAL, 843);
            let root = fx.emit_host_el(&mut b, e, "section", Some(arr));
            b.terminate(e, RTerm::Return(Some(root)));
            let f = b.finish();
            fx.add_fn("error_boundary_body", eb_id, f, &[]);
        }
        fx.add_exported_root("export_error_boundary", "error_boundary_body", eb_id, true);

        let susp_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                susp_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _p = b.param(JS_VAL, O);
            let susp_comp =
                IslandFixture::emit_extern(&mut b, e, b_suspense, s_ext, vec![], Some(JS_VAL), 844)
                    .unwrap();
            let sp = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 845);
            let susp_el = fx.emit_react_el(&mut b, e, susp_comp, sp);
            let root = fx.emit_host_el(&mut b, e, "section", Some(susp_el));
            b.terminate(e, RTerm::Return(Some(root)));
            let f = b.finish();
            fx.add_fn("suspense_body", susp_id, f, &[]);
        }
        fx.add_exported_root("export_suspense", "suspense_body", susp_id, true);

        let _touched = fx.run_island();

        // All VdomOnly roots rewrite directly to their body function (1 arg, no island wrapper).
        assert_eq!(
            fx.direct_callees_of("export_unsup_hook"),
            vec![("unsup_hook_body".to_owned(), 1)]
        );
        assert_eq!(
            fx.direct_callees_of("export_user_portal"),
            vec![("user_portal_body".to_owned(), 1)]
        );
        assert_eq!(
            fx.direct_callees_of("export_ext_ctx"),
            vec![("ext_ctx_body".to_owned(), 1)]
        );
        assert!(!fx.has_active_branch("ext_ctx_body"));
        assert_eq!(
            fx.direct_callees_of("export_sibling_foreign"),
            vec![("sibling_foreign_body".to_owned(), 1)]
        );
        assert_eq!(
            fx.direct_callees_of("export_error_boundary"),
            vec![("error_boundary_body".to_owned(), 1)]
        );
        assert_eq!(
            fx.direct_callees_of("export_suspense"),
            vec![("suspense_body".to_owned(), 1)]
        );

        // ContextConsumers root is PureDom, child is DomChild, and child `useContext` -> `rt.ux`.
        assert_eq!(
            fx.direct_callees_of("export_ctx_consumers"),
            vec![("rt_run_pure".to_owned(), 2)]
        );
        assert!(fx.has_dom_child_tag(&themed_once_name));
        assert!(fx.has_active_branch("themed_row_body"));
        assert_eq!(
            fx.rt_method_calls_of("themed_row_body"),
            BTreeSet::from(["ux".to_owned()])
        );
    }

    #[test]
    fn island_rewrites_invoke_hook_sites_preserving_unwind_edges_and_preabi_validity() {
        let mut fx = IslandFixture::new();
        let b_us = fx.extern_call_bytes("react", "useState");
        let b_ue = fx.extern_call_bytes("react", "useEffect");
        let b_uf = fx.extern_call_bytes("react", "useRef");
        let s_hook = fx.interns.intern_str("hook");

        // Build a PureDom component whose entry block contains BOTH a plain `useRef` op AND a
        // result-bearing `Invoke` `useState`, followed by a void `Invoke` `useEffect`, sharing a
        // cleanup unwind block (`Throw(None)`).
        let body_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                body_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let raw_props = b.param(JS_VAL, O);
            let b_after_state = b.block();
            let b_after_effect = b.block();
            let b_unwind = b.block();

            // Plain hook in entry block before Invoke hook.
            let ref_v = IslandFixture::emit_extern(
                &mut b,
                e,
                b_uf,
                s_hook,
                vec![raw_props],
                Some(JS_VAL),
                850,
            )
            .unwrap();

            // Result-bearing Invoke `useState(ref_v)`.
            let state_v = b.invoke_op(
                e,
                CallLikeThrowingOpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: synthetic_def(851),
                            instantiation: 0,
                        },
                        link_name: s_hook,
                    },
                    args: vec![ref_v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(b_us)),
                },
                JS_VAL,
                O,
                BlockTarget {
                    block: b_after_state,
                    args: vec![],
                },
                BlockTarget {
                    block: b_unwind,
                    args: vec![],
                },
            );

            // Void Invoke `useEffect(state_v, raw_props)`.
            b.invoke_effect(
                b_after_state,
                ThrowingOpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: synthetic_def(852),
                            instantiation: 0,
                        },
                        link_name: s_hook,
                    },
                    args: vec![state_v, raw_props],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(b_ue)),
                },
                O,
                BlockTarget {
                    block: b_after_effect,
                    args: vec![],
                },
                BlockTarget {
                    block: b_unwind,
                    args: vec![],
                },
            );

            // Normal exit returns `<div>{state_v}</div>`.
            let div = fx.emit_host_el(&mut b, b_after_effect, "div", Some(state_v));
            b.terminate(b_after_effect, RTerm::Return(Some(div)));

            // Unwind rethrow block.
            b.terminate(b_unwind, RTerm::Throw(None));

            let f = b.finish();
            fx.add_fn("invoke_body", body_id, f, &[]);
        }
        fx.add_exported_root("export_invoke", "invoke_body", body_id, true);

        let touched = fx.run_island();
        assert!(touched.contains(&JsName::from("export_invoke")));
        assert!(touched.contains(&JsName::from("invoke_body")));
        assert_eq!(
            fx.direct_callees_of("export_invoke"),
            vec![("rt_run_pure".to_owned(), 2)]
        );
        assert!(fx.has_active_branch("invoke_body"));
        assert_eq!(
            fx.rt_method_calls_of("invoke_body"),
            BTreeSet::from(["ue".to_owned(), "uf".to_owned(), "us".to_owned()])
        );

        // Confirm rewritten `invoke_body` still has `RTerm::Invoke` edges (both island and vdom
        // branches preserve unwind protection!) and passes strict `PreAbi` re-verification.
        let rewritten = fx.funcs[&JsName::from("invoke_body")].as_ref().unwrap();
        let interns = fx.table[&JsName::from("invoke_body")]
            .jir
            .interns()
            .unwrap();
        let invoke_count = rewritten
            .blocks
            .iter()
            .filter(|blk| matches!(blk.term, RTerm::Invoke { .. }))
            .count();
        assert_eq!(
            invoke_count, 4,
            "expected 2 Invoke hook sites x 2 branches (island + vdom) = 4 Invoke terminators"
        );
        rewritten
            .verify(&interns.types)
            .expect("rewritten Invoke-bearing function must pass full PreAbi verify");
    }

    #[test]
    fn island_hybrid_helper_vecarr_and_keyed_list_and_zero_host_vdom_only() {
        let mut fx = IslandFixture::new();
        let b_badge = fx.extern_get_module_bytes("react-memo-host", "HostBadge");
        let b_frag = fx.extern_get_module_bytes("react/jsx-runtime", "Fragment");
        let s_ext = fx.interns.intern_str("ext");
        let s_render_badge = fx.interns.intern_str("render_badge_helper");

        // Helper returning a keyed ForeignComp element (`<HostBadge key="k" />`).
        let helper_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                helper_id,
                Signature {
                    abi: AbiSignature::default(),
                    arguments: vec![],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let badge_comp =
                IslandFixture::emit_extern(&mut b, e, b_badge, s_ext, vec![], Some(JS_VAL), 860)
                    .unwrap();
            let props = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 861);
            let el = fx.emit_react_el(&mut b, e, badge_comp, props);
            let k_key = b.op(e, OpKind::Const(ConstTree::Str(fx.s_key)), REF_STR, O);
            let k_val = b.op(e, OpKind::Const(ConstTree::Str(s_ext)), REF_STR, O);
            let _ = fx.emit_marker(&mut b, e, fx.s_propset, vec![el, k_key, k_val], UNIT, 862);
            b.terminate(e, RTerm::Return(Some(el)));
            let f = b.finish();
            fx.add_fn("render_badge_helper", helper_id, f, &[]);
        }

        // Root with ONLY 1 host element (`<ul>`) + keyed list (`has_keyed_list == true`) + `VecArr`
        // -> qualifies for `HybridDom` via `has_keyed_list`!
        let keyed_hybrid_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                keyed_hybrid_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _raw_props = b.param(JS_VAL, O);
            let badge = fx.emit_direct(&mut b, e, helper_id, s_render_badge, vec![], JS_VAL);
            let arr = fx.emit_marker(&mut b, e, fx.s_vecarr, vec![badge], JS_VAL, 863);
            let ul = fx.emit_host_el(&mut b, e, "ul", Some(arr));
            b.terminate(e, RTerm::Return(Some(ul)));
            let f = b.finish();
            fx.add_fn(
                "keyed_hybrid_body",
                keyed_hybrid_id,
                f,
                &["render_badge_helper"],
            );
        }
        fx.add_exported_root(
            "export_keyed_hybrid",
            "keyed_hybrid_body",
            keyed_hybrid_id,
            true,
        );

        // Root rendering ONLY a Fragment (0 host DOM elements) -> VdomOnly!
        let frag_only_id = fx.alloc_id();
        {
            let mut b = FuncBuilder::new(
                frag_only_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![JS_VAL],
                    result: JS_VAL,
                },
            );
            let e = FuncBuilder::ENTRY;
            let _raw_props = b.param(JS_VAL, O);
            let frag_t =
                IslandFixture::emit_extern(&mut b, e, b_frag, s_ext, vec![], Some(JS_VAL), 864)
                    .unwrap();
            let props = fx.emit_marker(&mut b, e, fx.s_objlit, vec![], JS_VAL, 865);
            let el = fx.emit_react_el(&mut b, e, frag_t, props);
            b.terminate(e, RTerm::Return(Some(el)));
            let f = b.finish();
            fx.add_fn("frag_only_body", frag_only_id, f, &[]);
        }
        fx.add_exported_root("export_frag_only", "frag_only_body", frag_only_id, true);

        let _touched = fx.run_island();

        assert_eq!(
            fx.direct_callees_of("export_keyed_hybrid"),
            vec![("rt_run_hybrid".to_owned(), 2)]
        );
        assert_eq!(
            fx.direct_callees_of("export_frag_only"),
            vec![("frag_only_body".to_owned(), 1)]
        );
    }

    #[test]
    fn island_is_noop_when_dispatch_runtime_absent() {
        let interns = base_interns();
        let id = mk_id(9999);
        let mut b = FuncBuilder::new(
            id,
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![],
                result: U32,
            },
        );
        let e = FuncBuilder::ENTRY;
        let c = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(c)));
        let f = b.finish().into_verified::<PreAbi>(&interns.types).unwrap();

        let name = JsName::from("plain_fn");
        let mut table = BTreeMap::from([(name.clone(), mk_item("plain_fn", id, &interns, &[]))]);
        let mut funcs = BTreeMap::from([(name.clone(), Ok(f))]);
        let live = BTreeSet::from([name]);
        let items = ItemIndex::new();
        let facts = analysis::analyze_program(&table, &funcs, &live, &items);

        let touched = island::run(&mut table, &mut funcs, &live, &items, &facts);
        assert!(touched.is_empty());
    }
}

#[test]
fn scopes_does_not_absorb_stable_hook_setter_projection_off_reactive_pair() {
    use super::analysis::analyze_program;
    use crate::opt::memo_slots::is_memo_cache_alloc;

    let mut interns = base_interns();
    let plain_js = |id: TypeId| JsFacts::plain(id);
    let pair_ty = TypeId(2001);
    let str_unsized_ty = TypeId(2002);
    let ref_str = TypeId(2003);

    interns.intern_type(TypeDescriptor {
        id: pair_ty,
        name: None,
        kind: TypeKind::Tuple(vec![JS_VAL, JS_VAL]),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: JS_VAL,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: JS_VAL,
                    offset: 4,
                },
            ])),
            ..plain_js(pair_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: str_unsized_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: plain_js(str_unsized_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_unsized_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(ref_str),
    });

    let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
    let use_state_bytes = interns.intern_bytes(&encode_extern("react", "useState"));
    let jsx_bytes = interns.intern_bytes(&encode_extern("react/jsx-runtime", "jsx"));
    let s_c = interns.intern_str("react_c");
    let s_use_state = interns.intern_str("react_use_state");
    let s_jsx = interns.intern_str("react_jsx");
    let s_boxnew = interns.intern_str(HostIntrinsic::BoxNew.section_name());
    let s_objlit = interns.intern_str(HostIntrinsic::ObjLit.section_name());
    let s_div = interns.intern_str("div");
    let s_k_state = interns.intern_str("state");
    let s_k_onclick = interns.intern_str("onClick");

    let comp_id = mk_id(3001);
    let mut b = FuncBuilder::new(
        comp_id,
        Signature {
            abi: AbiSignature::default(),
            arguments: Vec::new(),
            result: JS_VAL,
        },
    );
    let e = FuncBuilder::ENTRY;
    let c0_size = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    let _c0 = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: mk_id(3002),
                link_name: s_c,
            },
            args: vec![c0_size],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
        },
        JS_VAL,
        O,
    );
    let init_v = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    let pair_v = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: mk_id(3003),
                link_name: s_use_state,
            },
            args: vec![init_v],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(use_state_bytes)),
        },
        pair_ty,
        O,
    );
    let state_v = b.op(
        e,
        OpKind::Field {
            base: pair_v,
            variant: None,
            field: 0,
        },
        JS_VAL,
        O,
    );
    let setter_v = b.op(
        e,
        OpKind::Field {
            base: pair_v,
            variant: None,
            field: 1,
        },
        JS_VAL,
        O,
    );
    let clos_v = b.op(
        e,
        OpKind::Aggregate {
            ty: EVENT_WRAPPER_CLOS,
            variant: 0,
            active_field: None,
            fields: vec![setter_v],
        },
        EVENT_WRAPPER_CLOS,
        O,
    );
    let cb_v = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: mk_id(3004),
                link_name: s_boxnew,
            },
            args: vec![clos_v],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section: s_boxnew,
                def: synthetic_def(3004),
                helpers: Vec::new(),
            }),
        },
        JS_VAL,
        O,
    );
    let k_state = b.op(e, OpKind::Const(ConstTree::Str(s_k_state)), ref_str, O);
    let k_onclick = b.op(e, OpKind::Const(ConstTree::Str(s_k_onclick)), ref_str, O);
    let props_v = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: mk_id(3005),
                link_name: s_objlit,
            },
            args: vec![k_state, state_v, k_onclick, cb_v],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section: s_objlit,
                def: synthetic_def(3005),
                helpers: Vec::new(),
            }),
        },
        JS_VAL,
        O,
    );
    let tag_v = b.op(e, OpKind::Const(ConstTree::Str(s_div)), ref_str, O);
    let el_v = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: mk_id(3006),
                link_name: s_jsx,
            },
            args: vec![tag_v, props_v],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(jsx_bytes)),
        },
        JS_VAL,
        O,
    );
    b.terminate(e, RTerm::Return(Some(el_v)));

    let fn_name = JsName::from("comp_stable_setter");
    let verified = b
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("comp_stable_setter verifies");
    let mut table = BTreeMap::from([(
        fn_name.clone(),
        mk_item("comp_stable_setter", comp_id, &interns, &[]),
    )]);
    let mut funcs = BTreeMap::from([(fn_name.clone(), Ok(verified))]);
    let live = BTreeSet::from([fn_name.clone()]);
    let items = ItemIndex::new();
    let heap = HeapPlan::default();

    let facts = analyze_program(&table, &funcs, &live, &items);
    let touched =
        scopes::memoize_c0_components(&mut table, &mut funcs, &live, &items, &heap, &facts);
    assert!(touched.contains(&fn_name));

    let out_fn = funcs[&fn_name].as_ref().unwrap();
    let out_interns = table[&fn_name].jir.interns().unwrap();
    out_fn
        .verify(&out_interns.types)
        .expect("rewritten function verifies");

    // Scope 1 (`cb = BoxNew(clos)`): 0 deps + 1 output = 1 slot (MUST NOT depend on `use_state_pair`!).
    // Scope 2 (`el = jsx(...)`): 1 dep (`state`) + 1 output = 2 slots.
    // Total upgraded cache size MUST be 3 slots (without Fix #1 it is 4 slots with `pair_ty` dep).
    let du = build_defs_and_uses(out_fn);
    let c_size = out_fn.blocks[RBlockId(0)]
        .plain_ops
        .iter()
        .find_map(|op| is_memo_cache_alloc(op, out_interns))
        .and_then(|arg| const_u32_val(out_fn, &out_interns.types, &du.defs, arg))
        .expect("upgraded c(N) call present in entry block");
    assert_eq!(
        c_size, 3,
        "expected 1 slot for 0-dep callback + 2 slots for 1-dep JSX = 3 total slots"
    );

    // `Field(use_state_pair, 1)` MUST remain in entry block `b0` (not absorbed into `cb`'s miss_bb).
    let setter_in_entry = out_fn.blocks[RBlockId(0)].plain_ops.iter().any(|op| {
        matches!(
            op.kind,
            OpKind::Field {
                base,
                variant: None,
                field: 1,
            } if base == pair_v
        )
    });
    assert!(
        setter_in_entry,
        "stable Field(use_state_pair, 1) must stay outside miss_bb as a 0-dep stable input"
    );
}

#[test]
fn scopes_absorbs_multi_use_builder_aggregate_via_deferred_fixpoint() {
    use super::analysis::analyze_program;
    use crate::opt::memo_slots::is_memo_cache_alloc;

    let mut interns = base_interns();
    let plain_js = |id: TypeId| JsFacts::plain(id);
    let builder_ty = TypeId(2101);
    let str_unsized_ty = TypeId(2102);
    let ref_str = TypeId(2103);
    let s_builder = interns.intern_str("PropsBuilder");

    interns.intern_type(TypeDescriptor {
        id: builder_ty,
        name: Some(s_builder),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 2101,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_builder,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: U32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..plain_js(builder_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: str_unsized_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: plain_js(str_unsized_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_unsized_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(ref_str),
    });

    let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
    let jsx_bytes = interns.intern_bytes(&encode_extern("react/jsx-runtime", "jsx"));
    let s_c = interns.intern_str("react_c");
    let s_jsx = interns.intern_str("react_jsx");
    let s_objlit = interns.intern_str(HostIntrinsic::ObjLit.section_name());
    let s_div = interns.intern_str("div");
    let s_k_a = interns.intern_str("a");
    let s_k_b = interns.intern_str("b");

    let comp_id = mk_id(3101);
    let mut b = FuncBuilder::new(
        comp_id,
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![U32, U32],
            result: JS_VAL,
        },
    );
    let e = FuncBuilder::ENTRY;
    let p_a = b.param(U32, O);
    let p_b = b.param(U32, O);
    let c0_size = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    let _c0 = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: mk_id(3102),
                link_name: s_c,
            },
            args: vec![c0_size],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
        },
        JS_VAL,
        O,
    );
    // Multi-use props builder `{ a, b }` read by two `Field` ops feeding the same JSX `ObjLit`.
    let builder_v = b.op(
        e,
        OpKind::Aggregate {
            ty: builder_ty,
            variant: 0,
            active_field: None,
            fields: vec![p_a, p_b],
        },
        builder_ty,
        O,
    );
    let f0 = b.op(
        e,
        OpKind::Field {
            base: builder_v,
            variant: None,
            field: 0,
        },
        U32,
        O,
    );
    let f1 = b.op(
        e,
        OpKind::Field {
            base: builder_v,
            variant: None,
            field: 1,
        },
        U32,
        O,
    );
    let k_a = b.op(e, OpKind::Const(ConstTree::Str(s_k_a)), ref_str, O);
    let k_b = b.op(e, OpKind::Const(ConstTree::Str(s_k_b)), ref_str, O);
    let props_v = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: mk_id(3103),
                link_name: s_objlit,
            },
            args: vec![k_a, f0, k_b, f1],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Marker {
                section: s_objlit,
                def: synthetic_def(3103),
                helpers: Vec::new(),
            }),
        },
        JS_VAL,
        O,
    );
    let tag_v = b.op(e, OpKind::Const(ConstTree::Str(s_div)), ref_str, O);
    let el_v = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: mk_id(3104),
                link_name: s_jsx,
            },
            args: vec![tag_v, props_v],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(jsx_bytes)),
        },
        JS_VAL,
        O,
    );
    b.terminate(e, RTerm::Return(Some(el_v)));

    let fn_name = JsName::from("comp_builder_agg");
    let verified = b
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("comp_builder_agg verifies");
    let mut table = BTreeMap::from([(
        fn_name.clone(),
        mk_item("comp_builder_agg", comp_id, &interns, &[]),
    )]);
    let mut funcs = BTreeMap::from([(fn_name.clone(), Ok(verified))]);
    let live = BTreeSet::from([fn_name.clone()]);
    let items = ItemIndex::new();
    let heap = HeapPlan::default();

    let facts = analyze_program(&table, &funcs, &live, &items);
    let touched =
        scopes::memoize_c0_components(&mut table, &mut funcs, &live, &items, &heap, &facts);
    assert!(touched.contains(&fn_name));

    let out_fn = funcs[&fn_name].as_ref().unwrap();
    let out_interns = table[&fn_name].jir.interns().unwrap();
    out_fn
        .verify(&out_interns.types)
        .expect("rewritten builder component verifies");

    // `Aggregate(PropsBuilder)` must have moved OUT of entry block `b0` into `miss_bb`!
    let agg_in_entry = out_fn.blocks[RBlockId(0)]
        .plain_ops
        .iter()
        .any(|op| matches!(op.kind, OpKind::Aggregate { ty, .. } if ty == builder_ty));
    assert!(
        !agg_in_entry,
        "multi-use PropsBuilder Aggregate must be absorbed into miss_bb, not stay in entry block"
    );
    let agg_in_miss = out_fn.blocks.iter_enumerated().any(|(bi, blk)| {
        bi != RBlockId(0)
            && blk
                .plain_ops
                .iter()
                .any(|op| matches!(op.kind, OpKind::Aggregate { ty, .. } if ty == builder_ty))
    });
    assert!(
        agg_in_miss,
        "absorbed PropsBuilder Aggregate must live inside miss_bb"
    );

    // 2 direct scalar deps (`a`, `b`) + 1 output = 3 slots (vs 2 slots with structural `PropsBuilder` dep).
    let du = build_defs_and_uses(out_fn);
    let c_size = out_fn.blocks[RBlockId(0)]
        .plain_ops
        .iter()
        .find_map(|op| is_memo_cache_alloc(op, out_interns))
        .and_then(|arg| const_u32_val(out_fn, &out_interns.types, &du.defs, arg))
        .expect("upgraded c(N) call present");
    assert_eq!(c_size, 3, "expected 2 scalar deps + 1 JSX output = 3 slots");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end PreAbi fixture verifying unbox_scalar rewrites i32 BoxNew/BoxVal/BoxRef (plain + Invoke, ByVal/ByRef/Tuple1/FnDef) and fails closed on u32 BoxMut and bool BoxTake"
)]
fn unbox_scalar_rewrites_boxnew_boxval_boxref_and_fails_closed_on_boxmut() {
    use mires_jir_ssa::repr::CallLikeThrowingOpKind;
    use mires_object::jir::semantic::DirectItemRef;
    use mires_object::jir::types::{SigAbi, SigDescriptor, VariantDescriptor};

    let mut interns = base_interns();
    let plain_js = |id: TypeId, int: Option<IntFacts>| JsFacts {
        shape: int.map_or(JsShape::Plain, JsShape::Int),
        ..JsFacts::plain(id)
    };

    let i32_ty = TypeId(2201);
    let ref_i32 = TypeId(2202);
    let tup_ref_i32 = TypeId(2203);
    let box_i32 = TypeId(2204);
    let box_u32 = TypeId(2205);
    let mut_ref_u32 = TypeId(2206);
    let box_bool = TypeId(2207);
    let opt_bool = TypeId(2208);
    let clos_byval_ty = TypeId(2210);
    let clos_byref_ty = TypeId(2211);
    let ref_mut_clos_byref_ty = TypeId(2212);
    let fndef_i32_ty = TypeId(2213);
    let clos_mut_u32_ty = TypeId(2214);

    let d_clos_byval = DefinitionId {
        crate_id: 2,
        local_hash: 2210,
    };
    let d_clos_byref = DefinitionId {
        crate_id: 2,
        local_hash: 2211,
    };
    let d_fndef_i32 = DefinitionId {
        crate_id: 2,
        local_hash: 2213,
    };
    let d_clos_mut_u32 = DefinitionId {
        crate_id: 2,
        local_hash: 2214,
    };

    let s_host_box = interns.intern_str("HostBox");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_fndef_link = interns.intern_str("read_i32_fn");
    let s_boxnew = interns.intern_str(HostIntrinsic::BoxNew.section_name());
    let s_boxval = interns.intern_str(HostIntrinsic::BoxVal.section_name());
    let s_boxref = interns.intern_str(HostIntrinsic::BoxRef.section_name());
    let s_boxmut = interns.intern_str(HostIntrinsic::BoxMut.section_name());
    let s_boxtake = interns.intern_str(HostIntrinsic::BoxTake.section_name());

    interns.intern_type(TypeDescriptor {
        id: i32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(
            i32_ty,
            Some(IntFacts {
                signed: true,
                width: IntWidth::W32,
            }),
        ),
    });
    interns.intern_type(TypeDescriptor {
        id: ref_i32,
        name: None,
        kind: TypeKind::Reference {
            pointee: i32_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..plain_js(ref_i32, None)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: tup_ref_i32,
        name: None,
        kind: TypeKind::Tuple(vec![ref_i32]),
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: ref_i32,
                offset: 0,
            }])),
            ..plain_js(tup_ref_i32, None)
        },
    });
    for (box_id, inner_id, hash) in [
        (box_i32, i32_ty, 2204u64),
        (box_u32, U32, 2205u64),
        (box_bool, BOOL, 2207u64),
    ] {
        interns.intern_type(TypeDescriptor {
            id: box_id,
            name: Some(s_host_box),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                args: vec![inner_id],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_host_box,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: U32,
                }),
                peeled: U32,
                ..plain_js(U32, None)
            },
        });
    }
    interns.intern_type(TypeDescriptor {
        id: mut_ref_u32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..plain_js(mut_ref_u32, None)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: opt_bool,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 2208,
            },
            args: vec![BOOL],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_some,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: BOOL,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(opt_bool, None),
    });
    interns.intern_type(TypeDescriptor {
        id: clos_byval_ty,
        name: None,
        kind: TypeKind::Closure {
            def: d_clos_byval,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::zst(),
        js: plain_js(clos_byval_ty, None),
    });
    interns.intern_type(TypeDescriptor {
        id: clos_byref_ty,
        name: None,
        kind: TypeKind::Closure {
            def: d_clos_byref,
            upvars: vec![i32_ty],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            shape: JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: i32_ty,
                offset: 0,
            }])),
            ..plain_js(clos_byref_ty, None)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: ref_mut_clos_byref_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: clos_byref_ty,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..plain_js(ref_mut_clos_byref_ty, None)
        },
    });
    let fndef_sig = interns.intern_sig(SigDescriptor {
        inputs: vec![ref_i32],
        output: i32_ty,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let fndef_item = ItemId {
        definition: d_fndef_i32,
        instantiation: 0,
    };
    interns.intern_type(TypeDescriptor {
        id: fndef_i32_ty,
        name: None,
        kind: TypeKind::FnDef {
            def: d_fndef_i32,
            sig: fndef_sig,
            instance: Some(DirectItemRef {
                item: fndef_item,
                link_name: s_fndef_link,
            }),
        },
        layout: LayoutFacts::zst(),
        js: plain_js(fndef_i32_ty, None),
    });
    interns.intern_type(TypeDescriptor {
        id: clos_mut_u32_ty,
        name: None,
        kind: TypeKind::Closure {
            def: d_clos_mut_u32,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::zst(),
        js: plain_js(clos_mut_u32_ty, None),
    });

    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };
    let mk_marker = |sec: StrId, salt: u64| {
        CallSemantic::Host(HostPayload::Marker {
            section: sec,
            def: synthetic_def(salt),
            helpers: Vec::new(),
        })
    };

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut live: BTreeSet<JsName> = BTreeSet::new();
    let mut item_map: BTreeMap<ItemId, ItemEntry> = BTreeMap::new();

    let mut add_fn = |name: &str, id: ItemId, args: Vec<TypeId>, ret: TypeId, func: Func| {
        let jn = JsName::new(name.to_owned());
        table.insert(jn.clone(), mk_item(name, id, &interns, &[]));
        let verified = func
            .into_verified::<PreAbi>(&interns.types)
            .unwrap_or_else(|e| panic!("test fn {name} invalid: {e:?}"));
        funcs.insert(jn.clone(), Ok(verified));
        live.insert(jn);
        item_map.insert(
            id,
            ItemEntry {
                name: name.to_owned(),
                params: Some(args.len()),
                result: Some(ret),
                arguments: args,
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
    };

    // Callee 1: By-value closure `(clos_byval_ty, &i32) -> i32`.
    {
        let id = ItemId {
            definition: d_clos_byval,
            instantiation: clos_byval_ty.0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![clos_byval_ty, ref_i32], i32_ty));
        let e = FuncBuilder::ENTRY;
        let _env = b.param(clos_byval_ty, O);
        let r = b.param(ref_i32, O);
        let v = b.op(e, OpKind::Deref(r), i32_ty, O);
        b.terminate(e, RTerm::Return(Some(v)));
        add_fn(
            "clos_byval_fn",
            id,
            vec![clos_byval_ty, ref_i32],
            i32_ty,
            b.finish(),
        );
    }

    // Callee 2: By-ref closure `(&mut clos_byref_ty, (&i32,)) -> i32`.
    {
        let id = ItemId {
            definition: d_clos_byref,
            instantiation: clos_byref_ty.0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![ref_mut_clos_byref_ty, tup_ref_i32], i32_ty));
        let e = FuncBuilder::ENTRY;
        let env_r = b.param(ref_mut_clos_byref_ty, O);
        let tup = b.param(tup_ref_i32, O);
        let env = b.op(e, OpKind::Deref(env_r), clos_byref_ty, O);
        let cap = b.op(
            e,
            OpKind::Field {
                base: env,
                variant: None,
                field: 0,
            },
            i32_ty,
            O,
        );
        let r = b.op(
            e,
            OpKind::Field {
                base: tup,
                variant: None,
                field: 0,
            },
            ref_i32,
            O,
        );
        let v = b.op(e, OpKind::Deref(r), i32_ty, O);
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: cap,
                r: v,
                ty: i32_ty,
            },
            i32_ty,
            O,
        );
        b.terminate(e, RTerm::Return(Some(sum)));
        add_fn(
            "clos_byref_fn",
            id,
            vec![ref_mut_clos_byref_ty, tup_ref_i32],
            i32_ty,
            b.finish(),
        );
    }

    // Callee 3: `FnDef` `(&i32) -> i32`.
    {
        let mut b = FuncBuilder::new(fndef_item, mk_sig(vec![ref_i32], i32_ty));
        let e = FuncBuilder::ENTRY;
        let r = b.param(ref_i32, O);
        let v = b.op(e, OpKind::Deref(r), i32_ty, O);
        b.terminate(e, RTerm::Return(Some(v)));
        add_fn("read_i32_fn", fndef_item, vec![ref_i32], i32_ty, b.finish());
    }

    // Callee 4: `BoxMut` closure for `u32` `(clos_mut_u32_ty, &mut u32) -> ()`.
    {
        let id = ItemId {
            definition: d_clos_mut_u32,
            instantiation: clos_mut_u32_ty.0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![clos_mut_u32_ty, mut_ref_u32], UNIT));
        let e = FuncBuilder::ENTRY;
        let _env = b.param(clos_mut_u32_ty, O);
        let _r = b.param(mut_ref_u32, O);
        b.terminate(e, RTerm::Return(None));
        add_fn(
            "clos_mut_u32_fn",
            id,
            vec![clos_mut_u32_ty, mut_ref_u32],
            UNIT,
            b.finish(),
        );
    }

    // Eligible `i32` producer: `make_i32(x: i32) -> HostBox<i32>` via plain `BoxNew`.
    {
        let id = mk_id(3201);
        let mut b = FuncBuilder::new(id, mk_sig(vec![i32_ty], box_i32));
        let e = FuncBuilder::ENTRY;
        let x = b.param(i32_ty, O);
        let boxed = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(3202),
                    link_name: s_boxnew,
                },
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_boxnew, 3202),
            },
            box_i32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(boxed)));
        add_fn("make_i32", id, vec![i32_ty], box_i32, b.finish());
    }

    // Eligible `i32` consumer: `BoxVal` + plain `BoxRef` (ByVal + FnDef) + `Invoke` `BoxRef` (ByRef + Tuple1).
    {
        let id = mk_id(3203);
        let mut b = FuncBuilder::new(id, mk_sig(vec![box_i32, i32_ty], i32_ty));
        let e = FuncBuilder::ENTRY;
        let cell = b.param(box_i32, O);
        let bias = b.param(i32_ty, O);
        let normal_bb = b.block();
        let unwind_bb = b.block();

        let v1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(3204),
                    link_name: s_boxval,
                },
                args: vec![cell],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_boxval, 3204),
            },
            i32_ty,
            O,
        );
        let c1 = b.op(e, OpKind::Const(ConstTree::Unit), clos_byval_ty, O);
        let v2 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(3205),
                    link_name: s_boxref,
                },
                args: vec![cell, c1],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_boxref, 3205),
            },
            i32_ty,
            O,
        );
        let fndef_v = b.op(e, OpKind::Const(ConstTree::Unit), fndef_i32_ty, O);
        let v3 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(3206),
                    link_name: s_boxref,
                },
                args: vec![cell, fndef_v],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_boxref, 3206),
            },
            i32_ty,
            O,
        );
        let c2 = b.op(
            e,
            OpKind::Aggregate {
                ty: clos_byref_ty,
                variant: 0,
                active_field: None,
                fields: vec![bias],
            },
            clos_byref_ty,
            O,
        );
        let v4 = b.invoke_op(
            e,
            CallLikeThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(3207),
                    link_name: s_boxref,
                },
                args: vec![cell, c2],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_boxref, 3207),
            },
            i32_ty,
            O,
            BlockTarget::bare(normal_bb),
            BlockTarget::bare(unwind_bb),
        );

        let s12 = b.op(
            normal_bb,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v1,
                r: v2,
                ty: i32_ty,
            },
            i32_ty,
            O,
        );
        let s34 = b.op(
            normal_bb,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v3,
                r: v4,
                ty: i32_ty,
            },
            i32_ty,
            O,
        );
        let total = b.op(
            normal_bb,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s12,
                r: s34,
                ty: i32_ty,
            },
            i32_ty,
            O,
        );
        b.terminate(normal_bb, RTerm::Return(Some(total)));
        b.terminate(unwind_bb, RTerm::Throw(None));
        add_fn("use_i32", id, vec![box_i32, i32_ty], i32_ty, b.finish());
    }

    // Disqualified `u32` (uses `BoxMut`): must stay completely untouched!
    {
        let id = mk_id(3210);
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32], U32));
        let e = FuncBuilder::ENTRY;
        let x = b.param(U32, O);
        let bu = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(3211),
                    link_name: s_boxnew,
                },
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_boxnew, 3211),
            },
            box_u32,
            O,
        );
        let cm = b.op(e, OpKind::Const(ConstTree::Unit), clos_mut_u32_ty, O);
        let _m = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(3212),
                    link_name: s_boxmut,
                },
                args: vec![bu, cm],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_boxmut, 3212),
            },
            UNIT,
            O,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(3213),
                    link_name: s_boxval,
                },
                args: vec![bu],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_boxval, 3213),
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        add_fn("u32_boxmut_fn", id, vec![U32], U32, b.finish());
    }

    // Disqualified `bool` (uses `BoxTake`): must stay completely untouched!
    {
        let id = mk_id(3220);
        let mut b = FuncBuilder::new(id, mk_sig(vec![BOOL], BOOL));
        let e = FuncBuilder::ENTRY;
        let x = b.param(BOOL, O);
        let bb_box = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(3221),
                    link_name: s_boxnew,
                },
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_boxnew, 3221),
            },
            box_bool,
            O,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(3222),
                    link_name: s_boxval,
                },
                args: vec![bb_box],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_boxval, 3222),
            },
            BOOL,
            O,
        );
        let _taken = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(3223),
                    link_name: s_boxtake,
                },
                args: vec![bb_box],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_boxtake, 3223),
            },
            opt_bool,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        add_fn("bool_boxtake_fn", id, vec![BOOL], BOOL, b.finish());
    }

    let items: ItemIndex = item_map;
    let touched = unbox_scalar::run(&mut table, &mut funcs, &live, &items);

    assert!(touched.contains(&JsName::from("make_i32")));
    assert!(touched.contains(&JsName::from("use_i32")));
    assert!(!touched.contains(&JsName::from("u32_boxmut_fn")));
    assert!(!touched.contains(&JsName::from("bool_boxtake_fn")));

    // 1. `make_i32`: `BoxNew` -> `RawToJs`, passes PreAbi verify + witness check.
    let make_fn = funcs[&JsName::from("make_i32")].as_ref().unwrap();
    let make_ins = table[&JsName::from("make_i32")].jir.interns().unwrap();
    make_fn.verify(&make_ins.types).expect("make_i32 verifies");
    assert!(make_fn
        .blocks
        .iter()
        .flat_map(|blk| blk.all_ops())
        .any(|op| call_host_intrinsic(op, make_ins) == Some(HostIntrinsic::RawToJs)));
    assert!(!make_fn
        .blocks
        .iter()
        .flat_map(|blk| blk.all_ops())
        .any(|op| call_host_intrinsic(op, make_ins) == Some(HostIntrinsic::BoxNew)));

    // 2. `use_i32`: zero `BoxVal`/`BoxRef`, has `RawFromJs`, direct calls to all 3 callees
    //    (with `clos_byref_fn` preserved as `RTerm::Invoke`), passes PreAbi verify + witness check.
    let use_fn = funcs[&JsName::from("use_i32")].as_ref().unwrap();
    let use_ins = table[&JsName::from("use_i32")].jir.interns().unwrap();
    use_fn.verify(&use_ins.types).expect("use_i32 verifies");
    let mut direct_callees = BTreeSet::new();
    let mut saw_raw_from = 0usize;
    for blk in &use_fn.blocks {
        for op in blk.all_ops() {
            let intr = call_host_intrinsic(op, use_ins);
            assert!(
                !matches!(intr, Some(HostIntrinsic::BoxVal | HostIntrinsic::BoxRef)),
                "unexpected remaining HostBox intrinsic in use_i32: {intr:?}"
            );
            if intr == Some(HostIntrinsic::RawFromJs) {
                saw_raw_from += 1;
            }
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                semantic: CallSemantic::Ordinary,
                ..
            } = &op.kind
            {
                if let Some(s) = use_ins.str(*link_name) {
                    direct_callees.insert(s.to_owned());
                }
            }
        }
    }
    assert_eq!(
        saw_raw_from, 4,
        "1 BoxVal + 3 BoxRef must emit 4 RawFromJs ops"
    );
    assert_eq!(
        direct_callees,
        BTreeSet::from([
            "clos_byref_fn".to_owned(),
            "clos_byval_fn".to_owned(),
            "read_i32_fn".to_owned(),
        ])
    );
    assert!(
        matches!(use_fn.blocks[RBlockId(0)].term, RTerm::Invoke { .. }),
        "Invoke BoxRef must stay an RTerm::Invoke preserving unwind edges"
    );

    // 3. `u32_boxmut_fn` and `bool_boxtake_fn` remain completely untouched (zero RawToJs/RawFromJs).
    for untouched_name in ["u32_boxmut_fn", "bool_boxtake_fn"] {
        let f = funcs[&JsName::from(untouched_name)].as_ref().unwrap();
        let ins = table[&JsName::from(untouched_name)].jir.interns().unwrap();
        assert!(!f.blocks.iter().flat_map(|blk| blk.all_ops()).any(|op| {
            matches!(
                call_host_intrinsic(op, ins),
                Some(HostIntrinsic::RawToJs | HostIntrinsic::RawFromJs)
            )
        }));
        assert!(f
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .any(|op| call_host_intrinsic(op, ins) == Some(HostIntrinsic::BoxNew)));
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end negative and positive SSR/conditional hook wrapper soundness test"
)]
fn conditional_hook_wrapper_blocks_unconditional_custom_hook_memo() {
    let mut interns = base_interns();
    let use_state_bytes = interns.intern_bytes(&encode_extern("react", "useState"));
    let s_use_state = interns.intern_str("useState");
    let s_cond_wrap = interns.intern_str("cond_use_state");
    let s_uncond_wrap = interns.intern_str("uncond_use_state");
    let s_compute = interns.intern_str("nontrivial_compute");

    let cond_wrap_id = ItemId {
        definition: synthetic_def(1),
        instantiation: 0,
    };
    let uncond_wrap_id = ItemId {
        definition: synthetic_def(2),
        instantiation: 0,
    };
    let compute_id = ItemId {
        definition: synthetic_def(3),
        instantiation: 0,
    };
    let ssr_caller_id = ItemId {
        definition: synthetic_def(4),
        instantiation: 0,
    };
    let client_hook_id = ItemId {
        definition: synthetic_def(5),
        instantiation: 0,
    };
    let react_hook_id = ItemId {
        definition: synthetic_def(6),
        instantiation: 0,
    };

    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };

    // 1. `nontrivial_compute(x: u32) -> u32`: render-pure loop so `nontrivial_fn` marks it.
    let mut cb = FuncBuilder::new(compute_id, mk_sig(vec![U32], U32));
    let ce = FuncBuilder::ENTRY;
    let cx = cb.param(U32, O);
    let cloop = cb.block();
    let cexit = cb.block();
    cb.terminate(
        ce,
        RTerm::Goto(BlockTarget {
            block: cloop,
            args: vec![cx],
        }),
    );
    let ci = cb.block_param(cloop, U32, O);
    let czero = cb.op(
        cloop,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    let cone = cb.op(
        cloop,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    let cdec = cb.op(
        cloop,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: ci,
            r: cone,
            ty: U32,
        },
        U32,
        O,
    );
    let cdone = cb.op(
        cloop,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: ci,
            r: czero,
            ty: U32,
        },
        BOOL,
        O,
    );
    cb.terminate(
        cloop,
        RTerm::Switch {
            scrut: cdone,
            scrut_ty: BOOL,
            cases: vec![SwitchCase {
                value: 1,
                target: BlockTarget {
                    block: cexit,
                    args: vec![ci],
                },
            }],
            default: BlockTarget {
                block: cloop,
                args: vec![cdec],
            },
        },
    );
    let cres = cb.block_param(cexit, U32, O);
    cb.terminate(cexit, RTerm::Return(Some(cres)));
    let compute_fn = cb
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("compute verifies");

    // 2. `cond_use_state(ssr_active: bool) -> u32`: calls React `useState` ONLY when `!ssr_active`
    //    (models `mires_react::hooks::use_state` while `SSR_ACTIVE` is live).
    let mut cwb = FuncBuilder::new(cond_wrap_id, mk_sig(vec![BOOL], U32));
    let cwe = FuncBuilder::ENTRY;
    let flag = cwb.param(BOOL, O);
    let ssr_bb = cwb.block();
    let react_bb = cwb.block();
    cwb.terminate(
        cwe,
        RTerm::Switch {
            scrut: flag,
            scrut_ty: BOOL,
            cases: vec![SwitchCase {
                value: 1,
                target: BlockTarget {
                    block: ssr_bb,
                    args: vec![],
                },
            }],
            default: BlockTarget {
                block: react_bb,
                args: vec![],
            },
        },
    );
    let ssr_val = cwb.op(
        ssr_bb,
        OpKind::Const(ConstTree::Scalar {
            bits: 7,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    cwb.terminate(ssr_bb, RTerm::Return(Some(ssr_val)));
    let init_val = cwb.op(
        react_bb,
        OpKind::Const(ConstTree::Scalar {
            bits: 7,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    let _hook_v = cwb.op(
        react_bb,
        OpKind::Call {
            callee: RCallee::Direct {
                item: react_hook_id,
                link_name: s_use_state,
            },
            args: vec![init_val],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(use_state_bytes)),
        },
        JS_VAL,
        O,
    );
    cwb.terminate(react_bb, RTerm::Return(Some(init_val)));
    let cond_wrap_fn = cwb
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("cond_use_state verifies");

    // 3. `uncond_use_state() -> u32`: unconditionally calls React `useState` (models client-only
    //    build where `dead_static_once` folded `SSR_ACTIVE` to `false`).
    let mut uwb = FuncBuilder::new(uncond_wrap_id, mk_sig(vec![], U32));
    let uwe = FuncBuilder::ENTRY;
    let uinit = uwb.op(
        uwe,
        OpKind::Const(ConstTree::Scalar {
            bits: 7,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    let _uhook = uwb.op(
        uwe,
        OpKind::Call {
            callee: RCallee::Direct {
                item: react_hook_id,
                link_name: s_use_state,
            },
            args: vec![uinit],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host(HostPayload::Extern(use_state_bytes)),
        },
        JS_VAL,
        O,
    );
    uwb.terminate(uwe, RTerm::Return(Some(uinit)));
    let uncond_wrap_fn = uwb
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("uncond_use_state verifies");

    // 4. `ssr_caller(flag: bool, x: u32) -> u32`: unconditionally calls `cond_use_state(flag)` and
    //    `nontrivial_compute(x)` (models `__mires_ssr_Dashboard`).
    let mut scb = FuncBuilder::new(ssr_caller_id, mk_sig(vec![BOOL, U32], U32));
    let sce = FuncBuilder::ENTRY;
    let sc_flag = scb.param(BOOL, O);
    let sc_x = scb.param(U32, O);
    let _st = scb.op(
        sce,
        OpKind::Call {
            callee: RCallee::Direct {
                item: cond_wrap_id,
                link_name: s_cond_wrap,
            },
            args: vec![sc_flag],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        U32,
        O,
    );
    let sc_out = scb.op(
        sce,
        OpKind::Call {
            callee: RCallee::Direct {
                item: compute_id,
                link_name: s_compute,
            },
            args: vec![sc_x],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        U32,
        O,
    );
    scb.terminate(sce, RTerm::Return(Some(sc_out)));
    let ssr_caller_fn = scb
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("ssr_caller verifies");

    // 5. `client_custom_hook(x: u32) -> u32`: unconditionally calls `uncond_use_state()` and
    //    `nontrivial_compute(x)` (control: MUST still be memoized).
    let mut chb = FuncBuilder::new(client_hook_id, mk_sig(vec![U32], U32));
    let che = FuncBuilder::ENTRY;
    let ch_x = chb.param(U32, O);
    let _ust = chb.op(
        che,
        OpKind::Call {
            callee: RCallee::Direct {
                item: uncond_wrap_id,
                link_name: s_uncond_wrap,
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        U32,
        O,
    );
    let ch_out = chb.op(
        che,
        OpKind::Call {
            callee: RCallee::Direct {
                item: compute_id,
                link_name: s_compute,
            },
            args: vec![ch_x],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        U32,
        O,
    );
    chb.terminate(che, RTerm::Return(Some(ch_out)));
    let client_hook_fn = chb
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("client_custom_hook verifies");

    let mut table = BTreeMap::new();
    table.insert(
        JsName::from("nontrivial_compute"),
        mk_item("nontrivial_compute", compute_id, &interns, &[]),
    );
    table.insert(
        JsName::from("cond_use_state"),
        mk_item("cond_use_state", cond_wrap_id, &interns, &[]),
    );
    table.insert(
        JsName::from("uncond_use_state"),
        mk_item("uncond_use_state", uncond_wrap_id, &interns, &[]),
    );
    table.insert(
        JsName::from("ssr_caller"),
        mk_item(
            "ssr_caller",
            ssr_caller_id,
            &interns,
            &["cond_use_state", "nontrivial_compute"],
        ),
    );
    table.insert(
        JsName::from("client_custom_hook"),
        mk_item(
            "client_custom_hook",
            client_hook_id,
            &interns,
            &["uncond_use_state", "nontrivial_compute"],
        ),
    );

    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::from("nontrivial_compute"), Ok(compute_fn));
    funcs.insert(JsName::from("cond_use_state"), Ok(cond_wrap_fn));
    funcs.insert(JsName::from("uncond_use_state"), Ok(uncond_wrap_fn));
    funcs.insert(JsName::from("ssr_caller"), Ok(ssr_caller_fn));
    funcs.insert(JsName::from("client_custom_hook"), Ok(client_hook_fn));

    let mut live: BTreeSet<JsName> = table.keys().cloned().collect();
    live.insert(JsName::new(mires_jsast::host::extern_import_name(
        "react/compiler-runtime",
        "c",
    )));
    let items_idx = ItemIndex::new();
    let heap = HeapPlan::default();

    let facts = super::analysis::analyze_program(&table, &funcs, &live, &items_idx);
    assert!(facts
        .calls_react_hook
        .contains(&JsName::from("cond_use_state")));
    assert!(facts.calls_react_hook.contains(&JsName::from("ssr_caller")));
    assert!(!facts
        .unconditional_custom_hooks
        .contains(&JsName::from("cond_use_state")));
    assert!(!facts
        .unconditional_custom_hooks
        .contains(&JsName::from("ssr_caller")));
    assert!(facts
        .unconditional_custom_hooks
        .contains(&JsName::from("client_custom_hook")));

    let touched = run(&mut table, &mut funcs, &live, &items_idx, &heap).touched;
    assert!(
        !touched.contains(&JsName::from("ssr_caller")),
        "caller of conditional hook wrapper must not receive entry c(N)"
    );
    assert!(
        touched.contains(&JsName::from("client_custom_hook")),
        "caller of unconditional hook wrapper must still be memoized"
    );
    let ssr_after = funcs[&JsName::from("ssr_caller")].as_ref().unwrap();
    let ssr_ins = table[&JsName::from("ssr_caller")].jir.interns().unwrap();
    assert!(!func_has_memo_cache(ssr_after, ssr_ins));
    let client_after = funcs[&JsName::from("client_custom_hook")].as_ref().unwrap();
    let client_ins = table[&JsName::from("client_custom_hook")]
        .jir
        .interns()
        .unwrap();
    assert!(func_has_memo_cache(client_after, client_ins));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies retained_scope_outputs O(1) dep check (unconditional vs conditional branch) and duplicate StrictEq elimination on NativeVec"
)]
fn scopes_retained_output_uses_o1_ref_eq_unconditionally_and_skips_duplicate_strict_eq() {
    let mut interns = base_interns();
    let plain_js = |id: TypeId| JsFacts::plain(id);
    let o = O;
    let vec_u32_ty = TypeId(2201);
    let pair_vec_ty = TypeId(2202);
    let s_vec = interns.intern_str("Vec");
    let s_c = interns.intern_str("react_c");
    let s_make_vec = interns.intern_str("make_vec");
    let s_make_pair = interns.intern_str("make_pair");
    let s_consume_vec = interns.intern_str("consume_vec");
    let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));

    interns.intern_type(TypeDescriptor {
        id: vec_u32_ty,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 2201,
            },
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..plain_js(vec_u32_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: pair_vec_ty,
        name: None,
        kind: TypeKind::Tuple(vec![vec_u32_ty, vec_u32_ty]),
        layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: vec_u32_ty,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: vec_u32_ty,
                    offset: 12,
                },
            ])),
            ..plain_js(pair_vec_ty)
        },
    });

    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut live: BTreeSet<JsName> = BTreeSet::new();
    let mut item_map: BTreeMap<ItemId, ItemEntry> = BTreeMap::new();

    let mut add_fn = |name: &str,
                      def: DefinitionId,
                      args: Vec<TypeId>,
                      ret: TypeId,
                      func: Func,
                      deps: &[&str]| {
        let jn = JsName::new(name.to_owned());
        let id = ItemId {
            definition: def,
            instantiation: 0,
        };
        table.insert(jn.clone(), mk_item(name, id, &interns, deps));
        let verified = func
            .into_verified::<PreAbi>(&interns.types)
            .unwrap_or_else(|e| panic!("test fn {name} invalid: {e:?}"));
        funcs.insert(jn.clone(), Ok(verified));
        live.insert(jn);
        item_map.insert(
            id,
            ItemEntry {
                name: name.to_owned(),
                params: Some(args.len()),
                result: Some(ret),
                arguments: args,
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
    };

    let d_make = DefinitionId {
        crate_id: 2,
        local_hash: 1,
    };
    let d_consume = DefinitionId {
        crate_id: 2,
        local_hash: 2,
    };
    let d_uncond = DefinitionId {
        crate_id: 2,
        local_hash: 3,
    };
    let d_cond = DefinitionId {
        crate_id: 2,
        local_hash: 4,
    };
    let d_make_pair = DefinitionId {
        crate_id: 2,
        local_hash: 5,
    };
    let d_tuple_field = DefinitionId {
        crate_id: 2,
        local_hash: 6,
    };

    // 1. Nontrivial render-pure `make_vec(x: u32) -> Vec<u32>`.
    {
        let id = ItemId {
            definition: d_make,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32], vec_u32_ty));
        let e = FuncBuilder::ENTRY;
        let x = b.param(U32, o);
        let loop_bb = b.block();
        let exit_bb = b.block();
        let lp = b.block_param(loop_bb, U32, o);
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: loop_bb,
                args: vec![x],
            }),
        );
        b.terminate(
            loop_bb,
            RTerm::Switch {
                scrut: lp,
                scrut_ty: U32,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(exit_bb),
                }],
                default: BlockTarget {
                    block: loop_bb,
                    args: vec![lp],
                },
            },
        );
        let v = b.op(
            exit_bb,
            OpKind::Aggregate {
                ty: vec_u32_ty,
                variant: 0,
                active_field: None,
                fields: vec![lp],
            },
            vec_u32_ty,
            o,
        );
        b.terminate(exit_bb, RTerm::Return(Some(v)));
        add_fn("make_vec", d_make, vec![U32], vec_u32_ty, b.finish(), &[]);
    }

    // 2. Nontrivial render-pure read-only `consume_vec(v: Vec<u32>) -> u32`.
    {
        let id = ItemId {
            definition: d_consume,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![vec_u32_ty], U32));
        let e = FuncBuilder::ENTRY;
        let v = b.param(vec_u32_ty, o);
        let f0 = b.op(
            e,
            OpKind::Field {
                base: v,
                variant: None,
                field: 0,
            },
            U32,
            o,
        );
        let loop_bb = b.block();
        let exit_bb = b.block();
        let lp = b.block_param(loop_bb, U32, o);
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: loop_bb,
                args: vec![f0],
            }),
        );
        b.terminate(
            loop_bb,
            RTerm::Switch {
                scrut: lp,
                scrut_ty: U32,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(exit_bb),
                }],
                default: BlockTarget {
                    block: loop_bb,
                    args: vec![lp],
                },
            },
        );
        b.terminate(exit_bb, RTerm::Return(Some(lp)));
        add_fn(
            "consume_vec",
            d_consume,
            vec![vec_u32_ty],
            U32,
            b.finish(),
            &[],
        );
    }

    // 3. Positive (`UncondComp`): `S1 = make_vec(x)` (`retain_if_equal`) and `S2 = consume_vec(S1)`
    //    are both unconditional (S2 post-dominates S1) -> S2 checks S1 in O(1) `StrictEq` only!
    {
        let id = ItemId {
            definition: d_uncond,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32], U32));
        let e = FuncBuilder::ENTRY;
        let x = b.param(U32, o);
        let z = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            o,
        );
        let _c = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(901),
                    link_name: s_c,
                },
                args: vec![z],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            o,
        );
        let v = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_make,
                        instantiation: 0,
                    },
                    link_name: s_make_vec,
                },
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            vec_u32_ty,
            o,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_consume,
                        instantiation: 0,
                    },
                    link_name: s_consume_vec,
                },
                args: vec![v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            o,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        add_fn(
            "UncondComp",
            d_uncond,
            vec![U32],
            U32,
            b.finish(),
            &["make_vec", "consume_vec"],
        );
    }

    // 4. Negative (`CondComp`): `S1 = make_vec(x)` is unconditional, while `S2 = consume_vec(S1)`
    //    is inside `if flag { ... } else { return 0 }` (does NOT post-dominate S1) -> S2 MUST keep
    //    structural equality AND must NOT emit a duplicate `StrictEq` inside `NativeVec` eq!
    {
        let id = ItemId {
            definition: d_cond,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32, BOOL], U32));
        let e = FuncBuilder::ENTRY;
        let x = b.param(U32, o);
        let flag = b.param(BOOL, o);
        let z = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            o,
        );
        let _c = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(902),
                    link_name: s_c,
                },
                args: vec![z],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            o,
        );
        let v = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_make,
                        instantiation: 0,
                    },
                    link_name: s_make_vec,
                },
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            vec_u32_ty,
            o,
        );
        let then_bb = b.block();
        let else_bb = b.block();
        b.terminate(
            e,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(then_bb),
                }],
                default: BlockTarget::bare(else_bb),
            },
        );
        let out = b.op(
            then_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_consume,
                        instantiation: 0,
                    },
                    link_name: s_consume_vec,
                },
                args: vec![v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            o,
        );
        b.terminate(then_bb, RTerm::Return(Some(out)));
        let zero = b.op(
            else_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            o,
        );
        b.terminate(else_bb, RTerm::Return(Some(zero)));
        add_fn(
            "CondComp",
            d_cond,
            vec![U32, BOOL],
            U32,
            b.finish(),
            &["make_vec", "consume_vec"],
        );
    }

    // 5. Nontrivial render-pure `make_pair(x: u32) -> (Vec<u32>, Vec<u32>)`.
    {
        let id = ItemId {
            definition: d_make_pair,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32], pair_vec_ty));
        let e = FuncBuilder::ENTRY;
        let x = b.param(U32, o);
        let loop_bb = b.block();
        let exit_bb = b.block();
        let lp = b.block_param(loop_bb, U32, o);
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: loop_bb,
                args: vec![x],
            }),
        );
        b.terminate(
            loop_bb,
            RTerm::Switch {
                scrut: lp,
                scrut_ty: U32,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(exit_bb),
                }],
                default: BlockTarget {
                    block: loop_bb,
                    args: vec![lp],
                },
            },
        );
        let v0 = b.op(
            exit_bb,
            OpKind::Aggregate {
                ty: vec_u32_ty,
                variant: 0,
                active_field: None,
                fields: vec![lp],
            },
            vec_u32_ty,
            o,
        );
        let v1 = b.op(
            exit_bb,
            OpKind::Aggregate {
                ty: vec_u32_ty,
                variant: 0,
                active_field: None,
                fields: vec![lp],
            },
            vec_u32_ty,
            o,
        );
        let pair = b.op(
            exit_bb,
            OpKind::Aggregate {
                ty: pair_vec_ty,
                variant: 0,
                active_field: None,
                fields: vec![v0, v1],
            },
            pair_vec_ty,
            o,
        );
        b.terminate(exit_bb, RTerm::Return(Some(pair)));
        add_fn(
            "make_pair",
            d_make_pair,
            vec![U32],
            pair_vec_ty,
            b.finish(),
            &[],
        );
    }

    // 6. Positive (`TupleFieldComp`): `S1 = make_pair(x)` (`retain_if_equal`) and
    //    `S2 = consume_vec(S1.0)` -> `S1.0` inherits O(1) `RetainedValue` `StrictEq`!
    {
        let id = ItemId {
            definition: d_tuple_field,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32], U32));
        let e = FuncBuilder::ENTRY;
        let x = b.param(U32, o);
        let z = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            o,
        );
        let _c0 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 1,
                        },
                        instantiation: 0,
                    },
                    link_name: s_c,
                },
                args: vec![z],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            o,
        );
        let pair = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_make_pair,
                        instantiation: 0,
                    },
                    link_name: s_make_pair,
                },
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            pair_vec_ty,
            o,
        );
        let f0 = b.op(
            e,
            OpKind::Field {
                base: pair,
                variant: None,
                field: 0,
            },
            vec_u32_ty,
            o,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_consume,
                        instantiation: 0,
                    },
                    link_name: s_consume_vec,
                },
                args: vec![f0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            o,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        add_fn(
            "TupleFieldComp",
            d_tuple_field,
            vec![U32],
            U32,
            b.finish(),
            &["make_pair", "consume_vec"],
        );
    }

    let heap = HeapPlan::default().with_native_vec(true);
    let facts = super::analysis::analyze_program(&table, &funcs, &live, &item_map);
    let touched = super::scopes::memoize_c0_components(
        &mut table, &mut funcs, &live, &item_map, &heap, &facts,
    );
    assert!(touched.contains(&JsName::from("UncondComp")));
    assert!(touched.contains(&JsName::from("CondComp")));

    let count_propget = |func: &Func, ins: &Interns, prop: &str| -> usize {
        let du = build_defs_and_uses(func);
        func.blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| {
                call_host_intrinsic(op, ins) == Some(HostIntrinsic::PropGet)
                    && matches!(&op.kind, OpKind::Call { args, .. }
                    if args.get(1).is_some_and(|&k| {
                        super::callbacks::static_str_of(func, ins, &du.defs, k).as_deref()
                            == Some(prop)
                    }))
            })
            .count()
    };
    let count_strict_eq = |func: &Func, ins: &Interns| -> usize {
        func.blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| call_host_intrinsic(op, ins) == Some(HostIntrinsic::StrictEq))
            .count()
    };

    // UncondComp: only S1's `retain_if_equal` reads `.buf` (2 `PropGet("buf")`: l_js and r_js);
    // S2 checks S1 in O(1) `StrictEq` with zero structural loop!
    let uncond_fn = funcs[&JsName::from("UncondComp")].as_ref().unwrap();
    let uncond_ins = table[&JsName::from("UncondComp")].jir.interns().unwrap();
    assert_eq!(
        count_propget(uncond_fn, uncond_ins, "buf"),
        2,
        "UncondComp consumer must check retained Vec output in O(1) StrictEq (only producer's retain_if_equal reads .buf)"
    );
    // StrictEq count in UncondComp: 1 (S1 dep x) + 1 (S1 retain sentinel) + 1 (S1 retain same_ref)
    // + 1 (S2 O(1) retained-output ref_eq) = 4!
    assert_eq!(
        count_strict_eq(uncond_fn, uncond_ins),
        4,
        "UncondComp must emit exactly 4 StrictEq ops (no sentinel check or structural loop on S2)"
    );

    // CondComp: S2 does NOT post-dominate S1 -> S2 keeps full `NativeVec` structural equality
    // (4 `PropGet("buf")`: 2 in S1's `retain_if_equal` + 2 in S2's dep check).
    let cond_fn = funcs[&JsName::from("CondComp")].as_ref().unwrap();
    let cond_ins = table[&JsName::from("CondComp")].jir.interns().unwrap();
    assert_eq!(
        count_propget(cond_fn, cond_ins, "buf"),
        4,
        "CondComp conditional consumer must fail closed to full NativeVec structural equality"
    );
    // StrictEq count in CondComp: 1 (S1 dep x) + 1 (S1 retain sentinel) + 1 (S1 retain same_ref)
    // + 1 (S2 dep sentinel) + 1 (S2 dep outer ref_eq) = 5 (NOT 6 — duplicate inner NativeVec
    // StrictEq is eliminated!).
    assert_eq!(
        count_strict_eq(cond_fn, cond_ins),
        5,
        "CondComp NativeVec dep check must eliminate duplicate inner StrictEq (5 total, not 6)"
    );

    // TupleFieldComp: S1's `retain_if_equal` reads `.buf` on both tuple fields (4 `PropGet("buf")`),
    // while S2 checks `pair.0` in O(1) `StrictEq` with zero extra `.buf` structural loops!
    assert!(touched.contains(&JsName::from("TupleFieldComp")));
    let tuple_fn = funcs[&JsName::from("TupleFieldComp")].as_ref().unwrap();
    let tuple_ins = table[&JsName::from("TupleFieldComp")]
        .jir
        .interns()
        .unwrap();
    assert_eq!(
        count_propget(tuple_fn, tuple_ins, "buf"),
        4,
        "TupleFieldComp consumer must check projected retained tuple field in O(1) StrictEq"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies keyed.rs reuses a single dominating Symbol.for(sentinel) with and without scopes.rs"
)]
fn keyed_lists_reuse_single_sentinel_with_and_without_scopes() {
    let mut interns = base_interns();
    let plain_js = |id: TypeId| JsFacts::plain(id);
    let o = O;
    let str_unsized_ty = TypeId(2301);
    let ref_str = TypeId(2302);
    interns.intern_type(TypeDescriptor {
        id: str_unsized_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: plain_js(str_unsized_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_unsized_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(ref_str),
    });

    let s_c = interns.intern_str("react_c");
    let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
    let s_objlit = interns.intern_str(HostIntrinsic::ObjLit.section_name());
    let s_arrlit = interns.intern_str(HostIntrinsic::ArrLit.section_name());
    let s_null = interns.intern_str(HostIntrinsic::Null.section_name());
    let s_k_typeof = interns.intern_str("$$typeof");
    let s_k_type = interns.intern_str("type");
    let s_k_key = interns.intern_str("key");
    let s_k_ref = interns.intern_str("ref");
    let s_k_props = interns.intern_str("props");
    let s_k_children = interns.intern_str("children");
    let s_li = interns.intern_str("li");
    let s_div = interns.intern_str("div");
    let s_sym = interns.intern_str("sym");
    let s_render_list = interns.intern_str("render_list");
    let s_render_row = interns.intern_str("render_row");

    let mk_sig = |args: Vec<TypeId>, result: TypeId| Signature {
        abi: AbiSignature {
            parameters: args.len() as u16,
            ..AbiSignature::default()
        },
        arguments: args,
        result,
    };
    let mk_marker = |sec: StrId, hash: u64| {
        CallSemantic::Host(HostPayload::Marker {
            section: sec,
            def: synthetic_def(hash),
            helpers: vec![],
        })
    };

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut live: BTreeSet<JsName> = BTreeSet::new();
    let mut item_map: BTreeMap<ItemId, ItemEntry> = BTreeMap::new();

    let mut add_fn = |name: &str,
                      def: DefinitionId,
                      args: Vec<TypeId>,
                      ret: TypeId,
                      func: Func,
                      deps: &[&str]| {
        let jn = JsName::new(name.to_owned());
        let id = ItemId {
            definition: def,
            instantiation: 0,
        };
        table.insert(jn.clone(), mk_item(name, id, &interns, deps));
        let verified = func
            .into_verified::<PreAbi>(&interns.types)
            .unwrap_or_else(|e| panic!("test fn {name} invalid: {e:?}"));
        funcs.insert(jn.clone(), Ok(verified));
        live.insert(jn);
        item_map.insert(
            id,
            ItemEntry {
                name: name.to_owned(),
                params: Some(args.len()),
                result: Some(ret),
                arguments: args,
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
    };

    let d_row = DefinitionId {
        crate_id: 3,
        local_hash: 1,
    };
    let d_list = DefinitionId {
        crate_id: 3,
        local_hash: 2,
    };
    let d_with_scopes = DefinitionId {
        crate_id: 3,
        local_hash: 3,
    };
    let d_no_scopes = DefinitionId {
        crate_id: 3,
        local_hash: 4,
    };

    // 1. Keyed row helper `render_row(id: u32) -> Element`.
    {
        let id = ItemId {
            definition: d_row,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32], JS_VAL));
        let e = FuncBuilder::ENTRY;
        let row_id = b.param(U32, o);
        let k_typeof = b.op(e, OpKind::Const(ConstTree::Str(s_k_typeof)), ref_str, o);
        let v_sym = b.op(e, OpKind::Const(ConstTree::Str(s_sym)), ref_str, o);
        let k_type = b.op(e, OpKind::Const(ConstTree::Str(s_k_type)), ref_str, o);
        let v_li = b.op(e, OpKind::Const(ConstTree::Str(s_li)), ref_str, o);
        let k_key = b.op(e, OpKind::Const(ConstTree::Str(s_k_key)), ref_str, o);
        let k_ref = b.op(e, OpKind::Const(ConstTree::Str(s_k_ref)), ref_str, o);
        let v_null = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(910),
                    link_name: s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_null, 910),
            },
            JS_VAL,
            o,
        );
        let k_props = b.op(e, OpKind::Const(ConstTree::Str(s_k_props)), ref_str, o);
        let k_ch = b.op(e, OpKind::Const(ConstTree::Str(s_k_children)), ref_str, o);
        let props = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(911),
                    link_name: s_objlit,
                },
                args: vec![k_ch, row_id],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_objlit, 911),
            },
            JS_VAL,
            o,
        );
        let el = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(912),
                    link_name: s_objlit,
                },
                args: vec![
                    k_typeof, v_sym, k_type, v_li, k_key, row_id, k_ref, v_null, k_props, props,
                ],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_objlit, 912),
            },
            JS_VAL,
            o,
        );
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn("render_row", d_row, vec![U32], JS_VAL, b.finish(), &[]);
    }

    // 2. Pure list builder `render_list(n: u32) -> JsValue` looping and calling `render_row`.
    {
        let id = ItemId {
            definition: d_list,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32], JS_VAL));
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, o);
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            o,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            o,
        );
        let loop_bb = b.block();
        let body_bb = b.block();
        let exit_bb = b.block();
        let idx = b.block_param(loop_bb, U32, o);
        let last = b.block_param(loop_bb, JS_VAL, o);
        let init_null = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(913),
                    link_name: s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_null, 913),
            },
            JS_VAL,
            o,
        );
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: loop_bb,
                args: vec![zero, init_null],
            }),
        );
        let done = b.op(
            loop_bb,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: idx,
                r: n,
                ty: U32,
            },
            BOOL,
            o,
        );
        b.terminate(
            loop_bb,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit_bb),
                }],
                default: BlockTarget::bare(body_bb),
            },
        );
        let row = b.op(
            body_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_row,
                        instantiation: 0,
                    },
                    link_name: s_render_row,
                },
                args: vec![idx],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            o,
        );
        let next = b.op(
            body_bb,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: idx,
                r: one,
                ty: U32,
            },
            U32,
            o,
        );
        b.terminate(
            body_bb,
            RTerm::Goto(BlockTarget {
                block: loop_bb,
                args: vec![next, row],
            }),
        );
        b.terminate(exit_bb, RTerm::Return(Some(last)));
        add_fn(
            "render_list",
            d_list,
            vec![U32],
            JS_VAL,
            b.finish(),
            &["render_row"],
        );
    }

    // 3. `CompWithScopes`: has a 0-dep JSX scope (causing `scopes.rs` to hoist `sentinel`) PLUS
    //    two `render_list` keyed-list owners -> `keyed.rs` MUST reuse `scopes.rs`'s sentinel!
    {
        let id = ItemId {
            definition: d_with_scopes,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32, U32], JS_VAL));
        let e = FuncBuilder::ENTRY;
        let a = b.param(U32, o);
        let b_n = b.param(U32, o);
        let z = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            o,
        );
        let _c = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(914),
                    link_name: s_c,
                },
                args: vec![z],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            o,
        );
        // 0-dep static JSX scope so `scopes.rs` hoists `Symbol.for("react.memo_cache_sentinel")`.
        let k_typeof = b.op(e, OpKind::Const(ConstTree::Str(s_k_typeof)), ref_str, o);
        let v_sym = b.op(e, OpKind::Const(ConstTree::Str(s_sym)), ref_str, o);
        let k_type = b.op(e, OpKind::Const(ConstTree::Str(s_k_type)), ref_str, o);
        let v_div = b.op(e, OpKind::Const(ConstTree::Str(s_div)), ref_str, o);
        let k_key = b.op(e, OpKind::Const(ConstTree::Str(s_k_key)), ref_str, o);
        let k_ref = b.op(e, OpKind::Const(ConstTree::Str(s_k_ref)), ref_str, o);
        let v_null = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(915),
                    link_name: s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_null, 915),
            },
            JS_VAL,
            o,
        );
        let k_props = b.op(e, OpKind::Const(ConstTree::Str(s_k_props)), ref_str, o);
        let static_props = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(916),
                    link_name: s_objlit,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_objlit, 916),
            },
            JS_VAL,
            o,
        );
        let header_el = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(917),
                    link_name: s_objlit,
                },
                args: vec![
                    k_typeof,
                    v_sym,
                    k_type,
                    v_div,
                    k_key,
                    v_null,
                    k_ref,
                    v_null,
                    k_props,
                    static_props,
                ],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_objlit, 917),
            },
            JS_VAL,
            o,
        );
        let list1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_list,
                        instantiation: 0,
                    },
                    link_name: s_render_list,
                },
                args: vec![a],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            o,
        );
        let list2 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_list,
                        instantiation: 0,
                    },
                    link_name: s_render_list,
                },
                args: vec![b_n],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            o,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(918),
                    link_name: s_arrlit,
                },
                args: vec![header_el, list1, list2],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_arrlit, 918),
            },
            JS_VAL,
            o,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        add_fn(
            "CompWithScopes",
            d_with_scopes,
            vec![U32, U32],
            JS_VAL,
            b.finish(),
            &["render_list"],
        );
    }

    // 4. `CompNoScopes`: 0 non-list scopes (so `scopes.rs` hoists NO sentinel) PLUS two
    //    `render_list` keyed-list owners -> `keyed.rs` MUST hoist ONE sentinel and share it!
    {
        let id = ItemId {
            definition: d_no_scopes,
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(id, mk_sig(vec![U32, U32], JS_VAL));
        let e = FuncBuilder::ENTRY;
        let a = b.param(U32, o);
        let b_n = b.param(U32, o);
        let z = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            o,
        );
        let _c = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(919),
                    link_name: s_c,
                },
                args: vec![z],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(c_bytes)),
            },
            JS_VAL,
            o,
        );
        let list1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_list,
                        instantiation: 0,
                    },
                    link_name: s_render_list,
                },
                args: vec![a],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            o,
        );
        let list2 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_list,
                        instantiation: 0,
                    },
                    link_name: s_render_list,
                },
                args: vec![b_n],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            o,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(920),
                    link_name: s_arrlit,
                },
                args: vec![list1, list2],
                track_caller: CallerLocation::None,
                semantic: mk_marker(s_arrlit, 920),
            },
            JS_VAL,
            o,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        add_fn(
            "CompNoScopes",
            d_no_scopes,
            vec![U32, U32],
            JS_VAL,
            b.finish(),
            &["render_list"],
        );
    }

    let heap = HeapPlan::default();
    let touched = run(&mut table, &mut funcs, &live, &item_map, &heap).touched;
    assert!(touched.contains(&JsName::from("render_row")));
    assert!(touched.contains(&JsName::from("CompWithScopes")));
    assert!(touched.contains(&JsName::from("CompNoScopes")));

    let count_symbol_for_sentinel = |func: &Func, ins: &Interns| -> usize {
        let du = build_defs_and_uses(func);
        func.blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        args,
                        semantic: CallSemantic::Host(HostPayload::Extern(_)),
                        ..
                    } if args.len() == 1
                        && super::callbacks::static_str_of(func, ins, &du.defs, args[0]).as_deref()
                            == Some("react.memo_cache_sentinel")
                )
            })
            .count()
    };
    let count_map_new = |func: &Func, ins: &Interns| -> usize {
        func.blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| {
                super::common::decode_extern_desc(op, ins)
                    .is_some_and(|d| d.name == "Map" && matches!(d.op, JsOp::New { .. }))
            })
            .count()
    };

    for comp_name in ["CompWithScopes", "CompNoScopes"] {
        let f = funcs[&JsName::from(comp_name)].as_ref().unwrap();
        let ins = table[&JsName::from(comp_name)].jir.interns().unwrap();
        assert_eq!(
            count_map_new(f, ins),
            2,
            "{comp_name} must wrap both keyed-list owners with new Map()"
        );
        assert_eq!(
            count_symbol_for_sentinel(f, ins),
            1,
            "{comp_name} must emit exactly one Symbol.for(\"react.memo_cache_sentinel\") reused across all scopes and keyed-list owners"
        );
    }
}

struct KeyedPhase2Env {
    interns: Interns,
    ref_str: TypeId,
    f64_ty: TypeId,
    native_str_ty: TypeId,
    native_vec_i32_ty: TypeId,
    mut_ref_vec_i32_ty: TypeId,
    ref_vec_i32_ty: TypeId,
    native_vec_el_ty: TypeId,
    mut_ref_vec_el_ty: TypeId,
    opaque_ty: TypeId,
    s_c: StrId,
    c_bytes: mires_object::jir::BytesId,
    push_bytes: mires_object::jir::BytesId,
    s_objlit: StrId,
    s_arrlit: StrId,
    s_null: StrId,
    s_std_op: StrId,
    s_arr_push: StrId,
    s_erase: StrId,
    s_add: StrId,
    s_propset: StrId,
    s_vecarr: StrId,
    s_k_typeof: StrId,
    s_k_type: StrId,
    s_k_key: StrId,
    s_k_ref: StrId,
    s_k_props: StrId,
    s_k_children: StrId,
    s_k_class: StrId,
    s_li: StrId,
    s_div: StrId,
    s_span: StrId,
    s_sym: StrId,
    s_empty: StrId,
    s_selected: StrId,
    s_normal: StrId,
    table: BTreeMap<JsName, LinkItem>,
    funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>>,
    live: BTreeSet<JsName>,
    item_map: BTreeMap<ItemId, ItemEntry>,
}

impl KeyedPhase2Env {
    fn new() -> Self {
        let mut interns = base_interns();
        let plain_js = |id: TypeId, indirect: bool, clone: bool| JsFacts {
            is_indirect: indirect,
            needs_clone: clone,
            ..JsFacts::plain(id)
        };

        let str_unsized_ty = TypeId(2401);
        let ref_str = TypeId(2402);
        let f64_ty = TypeId(2403);
        let native_str_ty = TypeId(2404);
        let native_vec_i32_ty = TypeId(2405);
        let mut_ref_vec_i32_ty = TypeId(2406);
        let ref_vec_i32_ty = TypeId(2407);
        let native_vec_el_ty = TypeId(2408);
        let mut_ref_vec_el_ty = TypeId(2409);
        let opaque_ty = TypeId(2410);

        interns.intern_type(TypeDescriptor {
            id: str_unsized_ty,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
            js: plain_js(str_unsized_ty, false, false),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_str,
            name: None,
            kind: TypeKind::Reference {
                pointee: str_unsized_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(ref_str, false, false),
        });
        interns.intern_type(TypeDescriptor {
            id: f64_ty,
            name: None,
            kind: TypeKind::Float(crate::jir::types::FloatWidth::F64),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: plain_js(f64_ty, false, false),
        });

        let s_string = interns.intern_str("String");
        let mut str_desc = TypeDescriptor {
            id: native_str_ty,
            name: Some(s_string),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_string,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: JS_VAL,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Index(1),
                            ty: U32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(native_str_ty, true, true),
        };
        str_desc.layout.drop = crate::jir::types::DropKind::Own;
        interns.intern_type(str_desc);

        let s_vec = interns.intern_str("Vec");
        let mk_vec_desc = |id: TypeId, elem_ty: TypeId, hash: u64| {
            let mut d = TypeDescriptor {
                id,
                name: Some(s_vec),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: hash,
                    },
                    args: vec![elem_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_vec,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: StructCandidate::Vec(HeapAllocator::Global),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
                js: plain_js(id, true, true),
            };
            d.layout.drop = crate::jir::types::DropKind::Own;
            d
        };
        interns.intern_type(mk_vec_desc(native_vec_i32_ty, U32, 11));
        interns.intern_type(mk_vec_desc(native_vec_el_ty, JS_VAL, 12));
        for (rid, pointee, mutable) in [
            (mut_ref_vec_i32_ty, native_vec_i32_ty, true),
            (ref_vec_i32_ty, native_vec_i32_ty, false),
            (mut_ref_vec_el_ty, native_vec_el_ty, true),
        ] {
            interns.intern_type(TypeDescriptor {
                id: rid,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: plain_js(rid, false, false),
            });
        }

        let s_opaque = interns.intern_str("OpaqueUncacheable");
        let mut opaque_desc = TypeDescriptor {
            id: opaque_ty,
            name: Some(s_opaque),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 13,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_opaque,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: plain_js(opaque_ty, true, true),
        };
        opaque_desc.layout.drop = crate::jir::types::DropKind::Own;
        interns.intern_type(opaque_desc);

        let s_c = interns.intern_str("react_c");
        let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
        let push_enc = Descriptor {
            op: JsOp::Method {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "push".to_owned(),
            slots: BTreeMap::new(),
        }
        .encode();
        let push_bytes = interns.intern_bytes(
            push_enc
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .unwrap()
                .as_bytes(),
        );
        let s_objlit = interns.intern_str(HostIntrinsic::ObjLit.section_name());
        let s_arrlit = interns.intern_str(HostIntrinsic::ArrLit.section_name());
        let s_null = interns.intern_str(HostIntrinsic::Null.section_name());
        let s_std_op = interns.intern_str("std_op");
        let s_arr_push = interns.intern_str("arr_push");
        let s_erase = interns.intern_str(HostIntrinsic::Erase.section_name());
        let s_add = interns.intern_str(HostIntrinsic::Add.section_name());
        let s_propset = interns.intern_str(HostIntrinsic::PropSet.section_name());
        let s_vecarr = interns.intern_str(HostIntrinsic::VecArr.section_name());
        let s_k_typeof = interns.intern_str("$$typeof");
        let s_k_type = interns.intern_str("type");
        let s_k_key = interns.intern_str("key");
        let s_k_ref = interns.intern_str("ref");
        let s_k_props = interns.intern_str("props");
        let s_k_children = interns.intern_str("children");
        let s_k_class = interns.intern_str("className");
        let s_li = interns.intern_str("li");
        let s_div = interns.intern_str("div");
        let s_span = interns.intern_str("span");
        let s_sym = interns.intern_str("sym");
        let s_empty = interns.intern_str("");
        let s_selected = interns.intern_str("selected");
        let s_normal = interns.intern_str("normal");

        Self {
            interns,
            ref_str,
            f64_ty,
            native_str_ty,
            native_vec_i32_ty,
            mut_ref_vec_i32_ty,
            ref_vec_i32_ty,
            native_vec_el_ty,
            mut_ref_vec_el_ty,
            opaque_ty,
            s_c,
            c_bytes,
            push_bytes,
            s_objlit,
            s_arrlit,
            s_null,
            s_std_op,
            s_arr_push,
            s_erase,
            s_add,
            s_propset,
            s_vecarr,
            s_k_typeof,
            s_k_type,
            s_k_key,
            s_k_ref,
            s_k_props,
            s_k_children,
            s_k_class,
            s_li,
            s_div,
            s_span,
            s_sym,
            s_empty,
            s_selected,
            s_normal,
            table: BTreeMap::new(),
            funcs: BTreeMap::new(),
            live: BTreeSet::new(),
            item_map: BTreeMap::new(),
        }
    }

    fn mk_sig(args: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
            arguments: args,
            result,
        }
    }

    fn mk_marker(sec: StrId, hash: u64) -> CallSemantic {
        CallSemantic::Host(HostPayload::Marker {
            section: sec,
            def: synthetic_def(hash),
            helpers: vec![],
        })
    }

    fn emit_react_el(
        &self,
        b: &mut FuncBuilder,
        bb: RBlockId,
        tag: StrId,
        key_val: ValueId,
        props: ValueId,
        salt: u64,
    ) -> ValueId {
        let k_typeof = b.op(
            bb,
            OpKind::Const(ConstTree::Str(self.s_k_typeof)),
            self.ref_str,
            O,
        );
        let v_sym = b.op(
            bb,
            OpKind::Const(ConstTree::Str(self.s_sym)),
            self.ref_str,
            O,
        );
        let k_type = b.op(
            bb,
            OpKind::Const(ConstTree::Str(self.s_k_type)),
            self.ref_str,
            O,
        );
        let v_tag = b.op(bb, OpKind::Const(ConstTree::Str(tag)), self.ref_str, O);
        let k_key = b.op(
            bb,
            OpKind::Const(ConstTree::Str(self.s_k_key)),
            self.ref_str,
            O,
        );
        let k_ref = b.op(
            bb,
            OpKind::Const(ConstTree::Str(self.s_k_ref)),
            self.ref_str,
            O,
        );
        let v_null = b.op(
            bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(salt),
                    link_name: self.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: Self::mk_marker(self.s_null, salt),
            },
            JS_VAL,
            O,
        );
        let k_props = b.op(
            bb,
            OpKind::Const(ConstTree::Str(self.s_k_props)),
            self.ref_str,
            O,
        );
        b.op(
            bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(salt + 1),
                    link_name: self.s_objlit,
                },
                args: vec![
                    k_typeof, v_sym, k_type, v_tag, k_key, key_val, k_ref, v_null, k_props, props,
                ],
                track_caller: CallerLocation::None,
                semantic: Self::mk_marker(self.s_objlit, salt + 1),
            },
            JS_VAL,
            O,
        )
    }

    fn emit_c0(&self, b: &mut FuncBuilder, bb: RBlockId, salt: u64) -> ValueId {
        let z = b.op(
            bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.op(
            bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(salt),
                    link_name: self.s_c,
                },
                args: vec![z],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(self.c_bytes)),
            },
            JS_VAL,
            O,
        )
    }

    fn add_fn(
        &mut self,
        name: &str,
        def: DefinitionId,
        args: Vec<TypeId>,
        ret: TypeId,
        func: Func,
        deps: &[&str],
    ) {
        let jn = JsName::new(name.to_owned());
        let id = ItemId {
            definition: def,
            instantiation: 0,
        };
        self.table
            .insert(jn.clone(), mk_item(name, id, &self.interns, deps));
        let verified = func
            .into_verified::<PreAbi>(&self.interns.types)
            .unwrap_or_else(|e| panic!("test fn {name} invalid: {e:?}"));
        self.funcs.insert(jn.clone(), Ok(verified));
        self.live.insert(jn);
        self.item_map.insert(
            id,
            ItemEntry {
                name: name.to_owned(),
                params: Some(args.len()),
                result: Some(ret),
                arguments: args,
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
    }

    fn run_keyed(&mut self, heap: &HeapPlan) -> (BTreeSet<JsName>, BTreeMap<JsName, u32>) {
        let facts = analysis::analyze_program(&self.table, &self.funcs, &self.live, &self.item_map);
        keyed::memoize_keyed_lists_with_counts(
            &mut self.table,
            &mut self.funcs,
            &self.live,
            &self.item_map,
            heap,
            &facts,
        )
    }
}

fn count_extern_method(func: &Func, ins: &Interns, method_name: &str) -> usize {
    func.blocks
        .iter()
        .flat_map(|blk| blk.all_ops())
        .filter(|op| {
            decode_extern_desc(op, ins).is_some_and(|d| {
                d.name == method_name
                    && matches!(
                        d.op,
                        JsOp::Method {
                            root: MemberRoot::Argument,
                            ..
                        }
                    )
            })
        })
        .count()
}

fn count_extern_new(func: &Func, ins: &Interns, ctor_name: &str) -> usize {
    func.blocks
        .iter()
        .flat_map(|blk| blk.all_ops())
        .filter(|op| {
            decode_extern_desc(op, ins)
                .is_some_and(|d| d.name == ctor_name && matches!(d.op, JsOp::New { .. }))
        })
        .count()
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies A1 persistent generation-stamped Map, zero-alloc hit stamping, in-place miss update, and O(1) stale sweep"
)]
fn keyed_persistent_gen_map_inplace_update_and_sweep() {
    let mut env = KeyedPhase2Env::new();
    let s_row = env.interns.intern_str("render_row");
    let s_list = env.interns.intern_str("render_list");
    let d_row = DefinitionId {
        crate_id: 41,
        local_hash: 1,
    };
    let d_list = DefinitionId {
        crate_id: 41,
        local_hash: 2,
    };
    let d_app = DefinitionId {
        crate_id: 41,
        local_hash: 3,
    };

    // `render_row(id: u32, theme: u32) -> Element`
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_row,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let id = b.param(U32, O);
        let theme = b.param(U32, O);
        let k_ch = b.op(
            e,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let k_cls = b.op(
            e,
            OpKind::Const(ConstTree::Str(env.s_k_class)),
            env.ref_str,
            O,
        );
        let props = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4101),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, theme, k_cls, id],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4101),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, e, env.s_li, id, props, 4102);
        b.terminate(e, RTerm::Return(Some(el)));
        env.add_fn("render_row", d_row, vec![U32, U32], JS_VAL, b.finish(), &[]);
    }

    // `render_list(n: u32, theme: u32) -> JsValue`
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_list,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, O);
        let theme = b.param(U32, O);
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let init_null = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4104),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4104),
            },
            JS_VAL,
            O,
        );
        let loop_bb = b.block();
        let body_bb = b.block();
        let exit_bb = b.block();
        let idx = b.block_param(loop_bb, U32, O);
        let last = b.block_param(loop_bb, JS_VAL, O);
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: loop_bb,
                args: vec![zero, init_null],
            }),
        );
        let done = b.op(
            loop_bb,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: idx,
                r: n,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            loop_bb,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit_bb),
                }],
                default: BlockTarget::bare(body_bb),
            },
        );
        let row = b.op(
            body_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_row,
                        instantiation: 0,
                    },
                    link_name: s_row,
                },
                args: vec![idx, theme],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let next = b.op(
            body_bb,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: idx,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body_bb,
            RTerm::Goto(BlockTarget {
                block: loop_bb,
                args: vec![next, row],
            }),
        );
        b.terminate(exit_bb, RTerm::Return(Some(last)));
        env.add_fn(
            "render_list",
            d_list,
            vec![U32, U32],
            JS_VAL,
            b.finish(),
            &["render_row"],
        );
    }

    // `App(n: u32, theme: u32) -> JsValue`
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_app,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, O);
        let theme = b.param(U32, O);
        let _c = env.emit_c0(&mut b, e, 4105);
        let res = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_list,
                        instantiation: 0,
                    },
                    link_name: s_list,
                },
                args: vec![n, theme],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(res)));
        env.add_fn(
            "App",
            d_app,
            vec![U32, U32],
            JS_VAL,
            b.finish(),
            &["render_list"],
        );
    }

    let heap = HeapPlan::default();
    let (touched, counts) = env.run_keyed(&heap);
    assert!(touched.contains(&JsName::from("render_row")));
    assert!(touched.contains(&JsName::from("App")));
    assert_eq!(counts.get(&JsName::from("App")), Some(&1));

    // Verify `App` uses persistent cold-init `new Map()` + generation bump + O(1) stale sweep.
    let app_fn = env.funcs[&JsName::from("App")].as_ref().unwrap();
    let app_ins = env.table[&JsName::from("App")].jir.interns().unwrap();
    assert_eq!(count_extern_new(app_fn, app_ins, "Map"), 1);
    let map_new_in_entry = app_fn.blocks[RBlockId(0)].all_ops().any(|op| {
        decode_extern_desc(op, app_ins)
            .is_some_and(|d| d.name == "Map" && matches!(d.op, JsOp::New { .. }))
    });
    assert!(
        !map_new_in_entry,
        "new Map() must live in the cold init branch, never unconditionally in entry"
    );
    assert_eq!(count_extern_method(app_fn, app_ins, "entries"), 1);
    assert_eq!(count_extern_method(app_fn, app_ins, "next"), 1);
    assert_eq!(count_extern_method(app_fn, app_ins, "delete"), 1);
    let has_size_check = app_fn
        .blocks
        .iter()
        .flat_map(|blk| blk.all_ops())
        .any(|op| {
            call_host_intrinsic(op, app_ins) == Some(HostIntrinsic::PropGet)
                && matches!(&op.kind, OpKind::Call { args, .. } if args.len() == 2)
                && callbacks::static_str_of(
                    app_fn,
                    app_ins,
                    &build_defs_and_uses(app_fn).defs,
                    match &op.kind {
                        OpKind::Call { args, .. } => args[1],
                        _ => unreachable!(),
                    },
                )
                .as_deref()
                    == Some("size")
        });
    assert!(
        has_size_check,
        "frame pop must emit O(1) map.size !== state[2] check"
    );

    // Verify `render_row`: exactly 1 `Map.set` & 1 `ArrLit` (brand-new miss only), plus in-place
    // update block (`SlotSet` with ZERO `Map.set` and ZERO `ArrLit`), and zero-alloc hit path!
    let row_fn = env.funcs[&JsName::from("render_row")].as_ref().unwrap();
    let row_ins = env.table[&JsName::from("render_row")]
        .jir
        .interns()
        .unwrap();
    assert_eq!(count_extern_method(row_fn, row_ins, "get"), 1);
    assert_eq!(count_extern_method(row_fn, row_ins, "set"), 1);
    let row_arrlits = row_fn
        .blocks
        .iter()
        .flat_map(|blk| blk.all_ops())
        .filter(|op| call_host_intrinsic(op, row_ins) == Some(HostIntrinsic::ArrLit))
        .count();
    assert_eq!(
        row_arrlits, 1,
        "only brand-new key path may allocate an entry ArrLit (hit and in-place miss must allocate 0 arrays)"
    );
    let has_inplace_update_block = row_fn.blocks.iter().any(|blk| {
        let slot_sets = blk
            .plain_ops
            .iter()
            .filter(|op| call_host_intrinsic(op, row_ins) == Some(HostIntrinsic::SlotSet))
            .count();
        let map_sets = blk
            .plain_ops
            .iter()
            .filter(|op| {
                decode_extern_desc(op, row_ins)
                    .is_some_and(|d| d.name == "set" && matches!(d.op, JsOp::Method { .. }))
            })
            .count();
        let arrlits = blk
            .plain_ops
            .iter()
            .filter(|op| call_host_intrinsic(op, row_ins) == Some(HostIntrinsic::ArrLit))
            .count();
        slot_sets >= 3 && map_sets == 0 && arrlits == 0
    });
    assert!(
        has_inplace_update_block,
        "miss on existing key must mutate prev_entry in place via SlotSet with zero Map.set / ArrLit"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies A2 unstringified small-int Map keys (positive + external-use and f64 negative cases)"
)]
fn keyed_unstringified_smi_int_map_keys_and_negative_cases() {
    let mut env = KeyedPhase2Env::new();
    let s_row_smi = env.interns.intern_str("row_smi");
    let s_row_ext = env.interns.intern_str("row_ext");
    let s_row_f64 = env.interns.intern_str("row_f64");
    let d_smi = DefinitionId {
        crate_id: 42,
        local_hash: 1,
    };
    let d_ext = DefinitionId {
        crate_id: 42,
        local_hash: 2,
    };
    let d_f64 = DefinitionId {
        crate_id: 42,
        local_hash: 3,
    };
    let d_app = DefinitionId {
        crate_id: 42,
        local_hash: 4,
    };

    let build_stringify_key =
        |env: &KeyedPhase2Env, b: &mut FuncBuilder, bb: RBlockId, raw: ValueId, salt: u64| {
            let c_empty = b.op(
                bb,
                OpKind::Const(ConstTree::Str(env.s_empty)),
                env.ref_str,
                O,
            );
            let e_empty = b.op(
                bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(salt),
                        link_name: env.s_erase,
                    },
                    args: vec![c_empty],
                    track_caller: CallerLocation::None,
                    semantic: KeyedPhase2Env::mk_marker(env.s_erase, salt),
                },
                JS_VAL,
                O,
            );
            let e_raw = b.op(
                bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(salt + 1),
                        link_name: env.s_erase,
                    },
                    args: vec![raw],
                    track_caller: CallerLocation::None,
                    semantic: KeyedPhase2Env::mk_marker(env.s_erase, salt + 1),
                },
                JS_VAL,
                O,
            );
            b.op(
                bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(salt + 2),
                        link_name: env.s_add,
                    },
                    args: vec![e_empty, e_raw],
                    track_caller: CallerLocation::None,
                    semantic: KeyedPhase2Env::mk_marker(env.s_add, salt + 2),
                },
                JS_VAL,
                O,
            )
        };

    // 1. Positive: `row_smi(n: u32, label: u32) -> Element` looping `for i in 0..n` with `key = "" + i` only used in `el`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_smi,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, O);
        let label = b.param(U32, O);
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let init_null = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4203),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4203),
            },
            JS_VAL,
            O,
        );
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let id = b.block_param(hdr, U32, O);
        let last = b.block_param(hdr, JS_VAL, O);
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![zero, init_null],
            }),
        );
        let done = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: id,
                r: n,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit),
                }],
                default: BlockTarget::bare(body),
            },
        );
        let key_str = build_stringify_key(&env, &mut b, body, id, 4200);
        let k_ch = b.op(
            body,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let props = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4205),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, label],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4205),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, body, env.s_li, key_str, props, 4206);
        let nxt = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: id,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![nxt, el],
            }),
        );
        b.terminate(exit, RTerm::Return(Some(last)));
        env.add_fn("row_smi", d_smi, vec![U32, U32], JS_VAL, b.finish(), &[]);
    }

    // 2. Negative (external use): `row_ext(n: u32, label: u32)` loops and uses `key_str` outside `el`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_ext,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, O);
        let label = b.param(U32, O);
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let init_null = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4213),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4213),
            },
            JS_VAL,
            O,
        );
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let id = b.block_param(hdr, U32, O);
        let last = b.block_param(hdr, JS_VAL, O);
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![zero, init_null],
            }),
        );
        let done = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: id,
                r: n,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit),
                }],
                default: BlockTarget::bare(body),
            },
        );
        let key_str = build_stringify_key(&env, &mut b, body, id, 4210);
        let k_ch = b.op(
            body,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let props = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4215),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, label],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4215),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, body, env.s_li, key_str, props, 4216);
        let pair = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4218),
                    link_name: env.s_arrlit,
                },
                args: vec![el, key_str],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_arrlit, 4218),
            },
            JS_VAL,
            O,
        );
        let nxt = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: id,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![nxt, pair],
            }),
        );
        b.terminate(exit, RTerm::Return(Some(last)));
        env.add_fn("row_ext", d_ext, vec![U32, U32], JS_VAL, b.finish(), &[]);
    }

    // 3. Negative (`f64` key): `row_f64(n: u32, fid: f64, label: u32) -> Element` must NOT unstringify f64.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_f64,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, env.f64_ty, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, O);
        let fid = b.param(env.f64_ty, O);
        let label = b.param(U32, O);
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let init_null = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4223),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4223),
            },
            JS_VAL,
            O,
        );
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let i = b.block_param(hdr, U32, O);
        let last = b.block_param(hdr, JS_VAL, O);
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![zero, init_null],
            }),
        );
        let done = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit),
                }],
                default: BlockTarget::bare(body),
            },
        );
        let key_str = build_stringify_key(&env, &mut b, body, fid, 4220);
        let k_ch = b.op(
            body,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let props = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4225),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, label],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4225),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, body, env.s_li, key_str, props, 4226);
        let nxt = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![nxt, el],
            }),
        );
        b.terminate(exit, RTerm::Return(Some(last)));
        env.add_fn(
            "row_f64",
            d_f64,
            vec![U32, env.f64_ty, U32],
            JS_VAL,
            b.finish(),
            &[],
        );
    }

    // Component calling all three keyed helpers.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_app,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, env.f64_ty, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let id = b.param(U32, O);
        let fid = b.param(env.f64_ty, O);
        let label = b.param(U32, O);
        let _c = env.emit_c0(&mut b, e, 4230);
        let r1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_smi,
                        instantiation: 0,
                    },
                    link_name: s_row_smi,
                },
                args: vec![id, label],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let r2 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_ext,
                        instantiation: 0,
                    },
                    link_name: s_row_ext,
                },
                args: vec![id, label],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let r3 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_f64,
                        instantiation: 0,
                    },
                    link_name: s_row_f64,
                },
                args: vec![id, fid, label],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4231),
                    link_name: env.s_arrlit,
                },
                args: vec![r1, r2, r3],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_arrlit, 4231),
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        env.add_fn(
            "App",
            d_app,
            vec![U32, env.f64_ty, U32],
            JS_VAL,
            b.finish(),
            &["row_smi", "row_ext", "row_f64"],
        );
    }

    let heap = HeapPlan::default();
    let (touched, counts) = env.run_keyed(&heap);
    assert!(touched.contains(&JsName::from("row_smi")));
    assert!(touched.contains(&JsName::from("row_ext")));
    assert!(touched.contains(&JsName::from("row_f64")));
    assert_eq!(counts.get(&JsName::from("App")), Some(&3));

    let map_get_key_ty = |fname: &str| -> TypeId {
        let f = env.funcs[&JsName::from(fname)].as_ref().unwrap();
        let ins = env.table[&JsName::from(fname)].jir.interns().unwrap();
        f.blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .find_map(|op| {
                decode_extern_desc(op, ins)
                    .filter(|d| d.name == "get" && matches!(d.op, JsOp::Method { .. }))
                    .and_then(|_| match &op.kind {
                        OpKind::Call { args, .. } => args.get(1).map(|&k| f.values[k].ty),
                        _ => None,
                    })
            })
            .expect("Map.get must exist")
    };

    assert_eq!(
        map_get_key_ty("row_smi"),
        U32,
        "row_smi must unstringify `\"\" + id` and key Map directly on U32"
    );
    let smi_fn = env.funcs[&JsName::from("row_smi")].as_ref().unwrap();
    let smi_ins = env.table[&JsName::from("row_smi")].jir.interns().unwrap();
    let add_in_body = smi_fn.blocks[RBlockId(2)]
        .plain_ops
        .iter()
        .any(|op| call_host_intrinsic(op, smi_ins) == Some(HostIntrinsic::Add));
    assert!(
        !add_in_body,
        "stringification HostIntrinsic::Add must be sunk into miss_bb (absent from loop body lookup block)"
    );
    assert_eq!(
        map_get_key_ty("row_ext"),
        JS_VAL,
        "row_ext must NOT unstringify when stringified key has an external use"
    );
    assert_eq!(
        map_get_key_ty("row_f64"),
        JS_VAL,
        "row_f64 must NOT unstringify f64 keys"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies B1 static-str Erase stopping, constant-leaf diamond arm-tag narrowing, and empty nested-Map pruning"
)]
fn keyed_static_str_erase_diamond_arm_tag_and_empty_nested_pruning() {
    let mut env = KeyedPhase2Env::new();
    let s_static_erase = env.interns.intern_str("row_static_erase");
    let s_arm_tag = env.interns.intern_str("row_arm_tag");
    let s_bad_cell = env.interns.intern_str("bad_inner_cell");
    let s_bad_inner_list = env.interns.intern_str("render_bad_inner_list");
    let s_bad_nested_row = env.interns.intern_str("BadNestedRow");
    let s_outer_list = env.interns.intern_str("render_outer_list");

    let d_se = DefinitionId {
        crate_id: 43,
        local_hash: 1,
    };
    let d_at = DefinitionId {
        crate_id: 43,
        local_hash: 2,
    };
    let d_bc = DefinitionId {
        crate_id: 43,
        local_hash: 3,
    };
    let d_bil = DefinitionId {
        crate_id: 43,
        local_hash: 4,
    };
    let d_bnr = DefinitionId {
        crate_id: 43,
        local_hash: 5,
    };
    let d_ol = DefinitionId {
        crate_id: 43,
        local_hash: 6,
    };
    let d_app = DefinitionId {
        crate_id: 43,
        local_hash: 7,
    };

    // 1. `$aD` static-str `Erase` stopping: `if id == left { "selected" } else { "normal" }` -> `Erase` -> `className`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_se,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let id = b.param(U32, O);
        let left = b.param(U32, O);
        let cmp = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: id,
                r: left,
                ty: U32,
            },
            BOOL,
            O,
        );
        let b_sel = b.block();
        let b_norm = b.block();
        let b_join = b.block();
        let cls_str = b.block_param(b_join, env.ref_str, O);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: cmp,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(b_sel),
                }],
                default: BlockTarget::bare(b_norm),
            },
        );
        let s1 = b.op(
            b_sel,
            OpKind::Const(ConstTree::Str(env.s_selected)),
            env.ref_str,
            O,
        );
        b.terminate(
            b_sel,
            RTerm::Goto(BlockTarget {
                block: b_join,
                args: vec![s1],
            }),
        );
        let s2 = b.op(
            b_norm,
            OpKind::Const(ConstTree::Str(env.s_normal)),
            env.ref_str,
            O,
        );
        b.terminate(
            b_norm,
            RTerm::Goto(BlockTarget {
                block: b_join,
                args: vec![s2],
            }),
        );

        let cls_js = b.op(
            b_join,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4301),
                    link_name: env.s_erase,
                },
                args: vec![cls_str],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_erase, 4301),
            },
            JS_VAL,
            O,
        );
        let k_cls = b.op(
            b_join,
            OpKind::Const(ConstTree::Str(env.s_k_class)),
            env.ref_str,
            O,
        );
        let props = b.op(
            b_join,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4302),
                    link_name: env.s_objlit,
                },
                args: vec![k_cls, cls_js],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4302),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, b_join, env.s_div, id, props, 4303);
        b.terminate(b_join, RTerm::Return(Some(el)));
        env.add_fn(
            "row_static_erase",
            d_se,
            vec![U32, U32],
            JS_VAL,
            b.finish(),
            &[],
        );
    }

    // 2. Constant-leaf `Switch` diamond arm-tag narrowing (`&str` phi passed directly, no `Erase`).
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_at,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let id = b.param(U32, O);
        let left = b.param(U32, O);
        let right = b.param(U32, O);
        let cmp = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: left,
                r: right,
                ty: U32,
            },
            BOOL,
            O,
        );
        let b_sel = b.block();
        let b_norm = b.block();
        let b_join = b.block();
        let cls_str = b.block_param(b_join, env.ref_str, O);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: cmp,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(b_sel),
                }],
                default: BlockTarget::bare(b_norm),
            },
        );
        let s1 = b.op(
            b_sel,
            OpKind::Const(ConstTree::Str(env.s_selected)),
            env.ref_str,
            O,
        );
        b.terminate(
            b_sel,
            RTerm::Goto(BlockTarget {
                block: b_join,
                args: vec![s1],
            }),
        );
        let s2 = b.op(
            b_norm,
            OpKind::Const(ConstTree::Str(env.s_normal)),
            env.ref_str,
            O,
        );
        b.terminate(
            b_norm,
            RTerm::Goto(BlockTarget {
                block: b_join,
                args: vec![s2],
            }),
        );

        let k_cls = b.op(
            b_join,
            OpKind::Const(ConstTree::Str(env.s_k_class)),
            env.ref_str,
            O,
        );
        let k_ch = b.op(
            b_join,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let props = b.op(
            b_join,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4310),
                    link_name: env.s_objlit,
                },
                args: vec![k_cls, cls_str, k_ch, id],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4310),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, b_join, env.s_div, id, props, 4311);
        b.terminate(b_join, RTerm::Return(Some(el)));
        env.add_fn(
            "row_arm_tag",
            d_at,
            vec![U32, U32, U32],
            JS_VAL,
            b.finish(),
            &[],
        );
    }

    // 3. Pruning empty nested-Map frames: inner site fails planning due to `opaque_ty` dep!
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_bc,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, env.opaque_ty], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let cid = b.param(U32, O);
        let bad_dep = b.param(env.opaque_ty, O);
        let k_ch = b.op(
            e,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let k_cls = b.op(
            e,
            OpKind::Const(ConstTree::Str(env.s_k_class)),
            env.ref_str,
            O,
        );
        let props = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4320),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, bad_dep, k_cls, cid],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4320),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, e, env.s_span, cid, props, 4321);
        b.terminate(e, RTerm::Return(Some(el)));
        env.add_fn(
            "bad_inner_cell",
            d_bc,
            vec![U32, env.opaque_ty],
            JS_VAL,
            b.finish(),
            &[],
        );
    }
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_bil,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, env.opaque_ty], env.native_vec_el_ty),
        );
        let e = FuncBuilder::ENTRY;
        let cid = b.param(U32, O);
        let bad_dep = b.param(env.opaque_ty, O);
        let vec_v = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4323),
                    link_name: env.s_std_op,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            env.native_vec_el_ty,
            O,
        );
        let cell = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_bc,
                        instantiation: 0,
                    },
                    link_name: s_bad_cell,
                },
                args: vec![cid, bad_dep],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let v_mut = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(vec_v),
                path: vec![],
                mutable: true,
            },
            env.mut_ref_vec_el_ty,
            O,
        );
        let _push = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4324),
                    link_name: env.s_std_op,
                },
                args: vec![v_mut, cell],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            UNIT,
            O,
        );
        b.terminate(e, RTerm::Return(Some(vec_v)));
        env.add_fn(
            "render_bad_inner_list",
            d_bil,
            vec![U32, env.opaque_ty],
            env.native_vec_el_ty,
            b.finish(),
            &["bad_inner_cell"],
        );
    }
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_bnr,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, env.opaque_ty], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let rid = b.param(U32, O);
        let bad_dep = b.param(env.opaque_ty, O);
        let cells = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_bil,
                        instantiation: 0,
                    },
                    link_name: s_bad_inner_list,
                },
                args: vec![rid, bad_dep],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            env.native_vec_el_ty,
            O,
        );
        let arr = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4325),
                    link_name: env.s_vecarr,
                },
                args: vec![cells],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_vecarr, 4325),
            },
            JS_VAL,
            O,
        );
        let k_ch = b.op(
            e,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let props = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4326),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, arr],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4326),
            },
            JS_VAL,
            O,
        );
        let v_null_nr = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4329),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4329),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, e, env.s_div, v_null_nr, props, 4327);
        b.terminate(e, RTerm::Return(Some(el)));
        env.add_fn(
            "BadNestedRow",
            d_bnr,
            vec![U32, env.opaque_ty],
            JS_VAL,
            b.finish(),
            &["render_bad_inner_list"],
        );
    }
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_ol,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, env.opaque_ty], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, O);
        let bad_dep = b.param(env.opaque_ty, O);
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let init_null = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4333),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4333),
            },
            JS_VAL,
            O,
        );
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let rid = b.block_param(hdr, U32, O);
        let last = b.block_param(hdr, JS_VAL, O);
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![zero, init_null],
            }),
        );
        let done = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: rid,
                r: n,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit),
                }],
                default: BlockTarget::bare(body),
            },
        );
        let child = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_bnr,
                        instantiation: 0,
                    },
                    link_name: s_bad_nested_row,
                },
                args: vec![rid, bad_dep],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let k_key = b.op(
            body,
            OpKind::Const(ConstTree::Str(env.s_k_key)),
            env.ref_str,
            O,
        );
        let _ps = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4330),
                    link_name: env.s_propset,
                },
                args: vec![child, k_key, rid],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_propset, 4330),
            },
            UNIT,
            O,
        );
        let nxt = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: rid,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![nxt, child],
            }),
        );
        b.terminate(exit, RTerm::Return(Some(last)));
        env.add_fn(
            "render_outer_list",
            d_ol,
            vec![U32, env.opaque_ty],
            JS_VAL,
            b.finish(),
            &["BadNestedRow"],
        );
    }
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_app,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32, U32, env.opaque_ty], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let id = b.param(U32, O);
        let left = b.param(U32, O);
        let right = b.param(U32, O);
        let bad = b.param(env.opaque_ty, O);
        let _c = env.emit_c0(&mut b, e, 4340);
        let r1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_se,
                        instantiation: 0,
                    },
                    link_name: s_static_erase,
                },
                args: vec![id, left],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let r2 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_at,
                        instantiation: 0,
                    },
                    link_name: s_arm_tag,
                },
                args: vec![id, left, right],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let r3 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_ol,
                        instantiation: 0,
                    },
                    link_name: s_outer_list,
                },
                args: vec![id, bad],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4341),
                    link_name: env.s_arrlit,
                },
                args: vec![r1, r2, r3],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_arrlit, 4341),
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        env.add_fn(
            "App",
            d_app,
            vec![U32, U32, U32, env.opaque_ty],
            JS_VAL,
            b.finish(),
            &["row_static_erase", "row_arm_tag", "render_outer_list"],
        );
    }

    let heap = native_heap_plan();
    let (touched, _counts) = env.run_keyed(&heap);

    // 1. Static-str `Erase` stopping: `row_static_erase` instrumented, `left` NOT compared in StrictEq!
    assert!(touched.contains(&JsName::from("row_static_erase")));
    let se_fn = env.funcs[&JsName::from("row_static_erase")]
        .as_ref()
        .unwrap();
    let se_ins = env.table[&JsName::from("row_static_erase")]
        .jir
        .interns()
        .unwrap();
    let se_left = se_fn.blocks[RBlockId(0)].params[1];
    let left_in_strict_eq = se_fn.blocks.iter().flat_map(|blk| blk.all_ops()).any(|op| {
        call_host_intrinsic(op, se_ins) == Some(HostIntrinsic::StrictEq)
            && matches!(&op.kind, OpKind::Call { args, .. } if args.contains(&se_left))
    });
    assert!(
        !left_in_strict_eq,
        "row_static_erase must stop at static-str Erase(cls_str) and NEVER depend on `left`"
    );

    // 2. Constant-leaf `Switch` diamond arm-tag narrowing: `b_join` (RBlockId(3)) gets synthetic U32
    //    arm tag, and neither `left` nor `right` enters keyed StrictEq checks!
    assert!(touched.contains(&JsName::from("row_arm_tag")));
    let at_fn = env.funcs[&JsName::from("row_arm_tag")].as_ref().unwrap();
    let at_ins = env.table[&JsName::from("row_arm_tag")]
        .jir
        .interns()
        .unwrap();
    let at_left = at_fn.blocks[RBlockId(0)].params[1];
    let at_right = at_fn.blocks[RBlockId(0)].params[2];
    assert_eq!(
        at_fn.blocks[RBlockId(3)].params.len(),
        2,
        "join block of constant-leaf Switch diamond must receive synthetic u32 arm-tag param"
    );
    let leaked_lr = at_fn.blocks.iter().flat_map(|blk| blk.all_ops()).any(|op| {
        call_host_intrinsic(op, at_ins) == Some(HostIntrinsic::StrictEq)
            && matches!(&op.kind, OpKind::Call { args, .. } if args.contains(&at_left) || args.contains(&at_right))
    });
    assert!(
        !leaked_lr,
        "row_arm_tag must narrow constant-leaf diamond to compact arm tag without leaking left/right"
    );

    // 3. Pruning empty nested-Map frames: `bad_inner_cell` failed, so `BadNestedRow` MUST NOT emit `new Map()`.
    assert!(!touched.contains(&JsName::from("bad_inner_cell")));
    let bnr_fn = env.funcs[&JsName::from("BadNestedRow")].as_ref().unwrap();
    let bnr_ins = env.table[&JsName::from("BadNestedRow")]
        .jir
        .interns()
        .unwrap();
    assert_eq!(
        count_extern_new(bnr_fn, bnr_ins, "Map"),
        0,
        "BadNestedRow must NOT emit an empty nested Map frame when inner site was not instrumented"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies B2 prop-subset callee memo via packed slot_box for both Form 1 pure calls and Form 2 SESE loops"
)]
fn keyed_callee_prop_subset_memo_form1_and_form2() {
    let mut env = KeyedPhase2Env::new();
    let s_calc = env.interns.intern_str("calculate");
    let s_sheet_row = env.interns.intern_str("SheetRow");
    let s_render_rows = env.interns.intern_str("render_rows");
    let s_line = env.interns.intern_str("Line");
    let s_render_lines = env.interns.intern_str("render_lines");

    let d_calc = DefinitionId {
        crate_id: 44,
        local_hash: 1,
    };
    let d_sheet_row = DefinitionId {
        crate_id: 44,
        local_hash: 2,
    };
    let d_render_rows = DefinitionId {
        crate_id: 44,
        local_hash: 3,
    };
    let d_line = DefinitionId {
        crate_id: 44,
        local_hash: 4,
    };
    let d_render_lines = DefinitionId {
        crate_id: 44,
        local_hash: 5,
    };
    let d_app = DefinitionId {
        crate_id: 44,
        local_hash: 6,
    };

    // Form 1 helper: pure nontrivial `calculate(inputs: u32, rate: u32) -> NativeVec<u32>` (has loop!).
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_calc,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32], env.native_vec_i32_ty),
        );
        let e = FuncBuilder::ENTRY;
        let inputs = b.param(U32, O);
        let rate = b.param(U32, O);
        let vec_v = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4401),
                    link_name: env.s_std_op,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            env.native_vec_i32_ty,
            O,
        );
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let i = b.block_param(hdr, U32, O);
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![zero],
            }),
        );
        let done = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: i,
                r: inputs,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit),
                }],
                default: BlockTarget::bare(body),
            },
        );
        let prod = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Mul,
                l: i,
                r: rate,
                ty: U32,
            },
            U32,
            O,
        );
        let v_mut = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(vec_v),
                path: vec![],
                mutable: true,
            },
            env.mut_ref_vec_i32_ty,
            O,
        );
        let _push = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4402),
                    link_name: env.s_std_op,
                },
                args: vec![v_mut, prod],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            UNIT,
            O,
        );
        let nxt = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![nxt],
            }),
        );
        b.terminate(exit, RTerm::Return(Some(vec_v)));
        env.add_fn(
            "calculate",
            d_calc,
            vec![U32, U32],
            env.native_vec_i32_ty,
            b.finish(),
            &[],
        );
    }

    // Form 1 callee: `SheetRow(inputs: u32, rate: u32, sel: u32) -> Element`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_sheet_row,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let inputs = b.param(U32, O);
        let rate = b.param(U32, O);
        let sel = b.param(U32, O);
        let vals = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_calc,
                        instantiation: 0,
                    },
                    link_name: s_calc,
                },
                args: vec![inputs, rate],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            env.native_vec_i32_ty,
            O,
        );
        let vals_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(vals),
                path: vec![],
                mutable: false,
            },
            env.ref_vec_i32_ty,
            O,
        );
        let vlen = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4405),
                    link_name: env.s_std_op,
                },
                args: vec![vals_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            U32,
            O,
        );
        let k_ch = b.op(
            e,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let k_cls = b.op(
            e,
            OpKind::Const(ConstTree::Str(env.s_k_class)),
            env.ref_str,
            O,
        );
        let props = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4406),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, vlen, k_cls, sel],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4406),
            },
            JS_VAL,
            O,
        );
        let v_null = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4407),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4407),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, e, env.s_div, v_null, props, 4408);
        b.terminate(e, RTerm::Return(Some(el)));
        env.add_fn(
            "SheetRow",
            d_sheet_row,
            vec![U32, U32, U32],
            JS_VAL,
            b.finish(),
            &["calculate"],
        );
    }

    // Outer keyed site loop calling `SheetRow`: `render_rows(n, inputs, rate, sel) -> Element`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_render_rows,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32, U32, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, O);
        let inputs = b.param(U32, O);
        let rate = b.param(U32, O);
        let sel = b.param(U32, O);
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let init_null = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4411),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4411),
            },
            JS_VAL,
            O,
        );
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let id = b.block_param(hdr, U32, O);
        let last = b.block_param(hdr, JS_VAL, O);
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![zero, init_null],
            }),
        );
        let done = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: id,
                r: n,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit),
                }],
                default: BlockTarget::bare(body),
            },
        );
        let row_el = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_sheet_row,
                        instantiation: 0,
                    },
                    link_name: s_sheet_row,
                },
                args: vec![inputs, rate, sel],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let k_key = b.op(
            body,
            OpKind::Const(ConstTree::Str(env.s_k_key)),
            env.ref_str,
            O,
        );
        let _set = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4410),
                    link_name: env.s_propset,
                },
                args: vec![row_el, k_key, id],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_propset, 4410),
            },
            UNIT,
            O,
        );
        let nxt = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: id,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![nxt, row_el],
            }),
        );
        b.terminate(exit, RTerm::Return(Some(last)));
        env.add_fn(
            "render_rows",
            d_render_rows,
            vec![U32, U32, U32, U32],
            JS_VAL,
            b.finish(),
            &["SheetRow"],
        );
    }

    // Form 2 callee: `Line(text: NativeString, active: bool) -> Element` with inlined pure SESE loop.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_line,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![env.native_str_ty, BOOL], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let text = b.param(env.native_str_ty, O);
        let active = b.param(BOOL, O);
        let spans = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4420),
                    link_name: env.s_std_op,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            env.native_vec_el_ty,
            O,
        );
        let t_len = b.op(
            e,
            OpKind::Field {
                base: text,
                variant: None,
                field: 1,
            },
            U32,
            O,
        );
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let i = b.block_param(hdr, U32, O);
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![zero],
            }),
        );
        let done = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: i,
                r: t_len,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit),
                }],
                default: BlockTarget::bare(body),
            },
        );
        let k_ch_b = b.op(
            body,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let t_s = b.op(
            body,
            OpKind::Field {
                base: text,
                variant: None,
                field: 0,
            },
            JS_VAL,
            O,
        );
        let sp_props = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4421),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch_b, t_s],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4421),
            },
            JS_VAL,
            O,
        );
        let v_null_b = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4422),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4422),
            },
            JS_VAL,
            O,
        );
        let sp = env.emit_react_el(&mut b, body, env.s_span, v_null_b, sp_props, 4423);
        let sp_mut = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(spans),
                path: vec![],
                mutable: true,
            },
            env.mut_ref_vec_el_ty,
            O,
        );
        let _push = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4425),
                    link_name: env.s_std_op,
                },
                args: vec![sp_mut, sp],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            UNIT,
            O,
        );
        let nxt = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![nxt],
            }),
        );

        let arr = b.op(
            exit,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4426),
                    link_name: env.s_vecarr,
                },
                args: vec![spans],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_vecarr, 4426),
            },
            JS_VAL,
            O,
        );
        let k_ch = b.op(
            exit,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let k_cls = b.op(
            exit,
            OpKind::Const(ConstTree::Str(env.s_k_class)),
            env.ref_str,
            O,
        );
        let props = b.op(
            exit,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4427),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, arr, k_cls, active],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4427),
            },
            JS_VAL,
            O,
        );
        let v_null = b.op(
            exit,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4428),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4428),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, exit, env.s_div, v_null, props, 4429);
        b.terminate(exit, RTerm::Return(Some(el)));
        env.add_fn(
            "Line",
            d_line,
            vec![env.native_str_ty, BOOL],
            JS_VAL,
            b.finish(),
            &[],
        );
    }

    // Outer keyed site loop calling `Line`: `render_lines(n, text, active) -> Element`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_render_lines,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, env.native_str_ty, BOOL], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, O);
        let text = b.param(env.native_str_ty, O);
        let active = b.param(BOOL, O);
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let init_null = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4436),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4436),
            },
            JS_VAL,
            O,
        );
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let id = b.block_param(hdr, U32, O);
        let last = b.block_param(hdr, JS_VAL, O);
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![zero, init_null],
            }),
        );
        let done = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: id,
                r: n,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit),
                }],
                default: BlockTarget::bare(body),
            },
        );
        let line_el = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_line,
                        instantiation: 0,
                    },
                    link_name: s_line,
                },
                args: vec![text, active],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let k_key = b.op(
            body,
            OpKind::Const(ConstTree::Str(env.s_k_key)),
            env.ref_str,
            O,
        );
        let _set = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4435),
                    link_name: env.s_propset,
                },
                args: vec![line_el, k_key, id],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_propset, 4435),
            },
            UNIT,
            O,
        );
        let nxt = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: id,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![nxt, line_el],
            }),
        );
        b.terminate(exit, RTerm::Return(Some(last)));
        env.add_fn(
            "render_lines",
            d_render_lines,
            vec![U32, env.native_str_ty, BOOL],
            JS_VAL,
            b.finish(),
            &["Line"],
        );
    }

    // `App` calling both `render_rows` and `render_lines`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_app,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32, U32, U32, env.native_str_ty, BOOL], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let id = b.param(U32, O);
        let inputs = b.param(U32, O);
        let rate = b.param(U32, O);
        let sel = b.param(U32, O);
        let text = b.param(env.native_str_ty, O);
        let active = b.param(BOOL, O);
        let _c = env.emit_c0(&mut b, e, 4440);
        let r1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_render_rows,
                        instantiation: 0,
                    },
                    link_name: s_render_rows,
                },
                args: vec![id, inputs, rate, sel],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let r2 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_render_lines,
                        instantiation: 0,
                    },
                    link_name: s_render_lines,
                },
                args: vec![id, text, active],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4441),
                    link_name: env.s_arrlit,
                },
                args: vec![r1, r2],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_arrlit, 4441),
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        env.add_fn(
            "App",
            d_app,
            vec![U32, U32, U32, U32, env.native_str_ty, BOOL],
            JS_VAL,
            b.finish(),
            &["render_rows", "render_lines"],
        );
    }

    let heap = native_heap_plan();
    let (touched, counts) = env.run_keyed(&heap);
    assert_eq!(counts.get(&JsName::from("App")), Some(&2));
    assert!(
        touched.contains(&JsName::from("SheetRow")),
        "Form 1 SheetRow must be memoized"
    );
    assert!(
        touched.contains(&JsName::from("Line")),
        "Form 2 Line SESE loop must be memoized"
    );
    assert!(touched.contains(&JsName::from("render_rows")));
    assert!(touched.contains(&JsName::from("render_lines")));

    // Check `SheetRow` (Form 1): pops `$kc[1]`, stores/unpacks `RawToJs`/`RawFromJs`, never checks `sel`!
    let sr_fn = env.funcs[&JsName::from("SheetRow")].as_ref().unwrap();
    let sr_ins = env.table[&JsName::from("SheetRow")].jir.interns().unwrap();
    let sr_sel = sr_fn.blocks[RBlockId(0)].params[2];
    let sr_has_raw_to = sr_fn
        .blocks
        .iter()
        .flat_map(|blk| blk.all_ops())
        .any(|op| call_host_intrinsic(op, sr_ins) == Some(HostIntrinsic::RawToJs));
    let sr_has_raw_from = sr_fn
        .blocks
        .iter()
        .flat_map(|blk| blk.all_ops())
        .any(|op| call_host_intrinsic(op, sr_ins) == Some(HostIntrinsic::RawFromJs));
    assert!(
        sr_has_raw_to && sr_has_raw_from,
        "SheetRow must cache Vec<u32> via RawToJs/RawFromJs"
    );
    let sr_checks_sel = sr_fn.blocks.iter().flat_map(|blk| blk.all_ops()).any(|op| {
        call_host_intrinsic(op, sr_ins) == Some(HostIntrinsic::StrictEq)
            && matches!(&op.kind, OpKind::Call { args, .. } if args.contains(&sr_sel))
    });
    assert!(
        !sr_checks_sel,
        "SheetRow Form 1 sub-scope must NOT depend on `sel`"
    );

    // Check `render_rows` allocates packed `slot_box` of exact length 3 (`inputs, rate, out`).
    let rr_fn = env.funcs[&JsName::from("render_rows")].as_ref().unwrap();
    let rr_ins = env.table[&JsName::from("render_rows")]
        .jir
        .interns()
        .unwrap();
    let rr_has_slot_box_3 = rr_fn.blocks.iter().flat_map(|blk| blk.all_ops()).any(|op| {
        call_host_intrinsic(op, rr_ins) == Some(HostIntrinsic::ArrLit)
            && matches!(&op.kind, OpKind::Call { args, .. } if args.len() == 3)
    });
    assert!(
        rr_has_slot_box_3,
        "render_rows must allocate exact 3-slot slot_box for SheetRow"
    );

    // Check `Line` (Form 2): pops `$kc[1]`, caches `spans` via `RawToJs`/`RawFromJs`, never checks `active`!
    let ln_fn = env.funcs[&JsName::from("Line")].as_ref().unwrap();
    let ln_ins = env.table[&JsName::from("Line")].jir.interns().unwrap();
    let ln_active = ln_fn.blocks[RBlockId(0)].params[1];
    let ln_has_raw_to = ln_fn
        .blocks
        .iter()
        .flat_map(|blk| blk.all_ops())
        .any(|op| call_host_intrinsic(op, ln_ins) == Some(HostIntrinsic::RawToJs));
    let ln_has_raw_from = ln_fn
        .blocks
        .iter()
        .flat_map(|blk| blk.all_ops())
        .any(|op| call_host_intrinsic(op, ln_ins) == Some(HostIntrinsic::RawFromJs));
    assert!(
        ln_has_raw_to && ln_has_raw_from,
        "Line must cache SESE Vec<Element> via RawToJs/RawFromJs"
    );
    let ln_checks_active = ln_fn.blocks.iter().flat_map(|blk| blk.all_ops()).any(|op| {
        call_host_intrinsic(op, ln_ins) == Some(HostIntrinsic::StrictEq)
            && matches!(&op.kind, OpKind::Call { args, .. } if args.contains(&ln_active))
    });
    assert!(
        !ln_checks_active,
        "Line Form 2 SESE sub-scope must NOT depend on `active`"
    );

    // Check `render_lines` allocates packed `slot_box` of exact length 2 (`text.s, out`).
    let rl_fn = env.funcs[&JsName::from("render_lines")].as_ref().unwrap();
    let rl_ins = env.table[&JsName::from("render_lines")]
        .jir
        .interns()
        .unwrap();
    let rl_has_slot_box_2 = rl_fn.blocks.iter().flat_map(|blk| blk.all_ops()).any(|op| {
        call_host_intrinsic(op, rl_ins) == Some(HostIntrinsic::ArrLit)
            && matches!(&op.kind, OpKind::Call { args, .. } if args.len() == 2)
    });
    assert!(
        rl_has_slot_box_2,
        "render_lines must allocate exact 2-slot slot_box for Line"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies B3 condition-narrowed guarded SESE body sinking (Tree is_open pattern)"
)]
fn keyed_condition_narrowed_guarded_sese_body_sinking() {
    let mut env = KeyedPhase2Env::new();
    let s_tree = env.interns.intern_str("render_tree");
    let d_tree = DefinitionId {
        crate_id: 45,
        local_hash: 1,
    };
    let d_app = DefinitionId {
        crate_id: 45,
        local_hash: 2,
    };

    // `render_tree(n: u32, expanded: u32, child_val: u32) -> JsValue`
    // Outer loop over `id in 0..n`:
    //   guard_bb: `entries = ArrLit([])`; `is_open = (expanded == id)`; `Switch(is_open): 1 -> body_pre, 0 -> merge_bb`
    //   body_pre: `Goto(inner_hdr(0))`
    //   inner_hdr(j): `j == 2 -> merge_bb`, else `inner_body`
    //   inner_body: `ch = span(child_val); entries.push(ch); Goto(inner_hdr(j + 1))`
    //   merge_bb: `el = div(key = id, children = entries); Goto(outer_hdr(id + 1, el))`
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_tree,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, O);
        let expanded = b.param(U32, O);
        let child_val = b.param(U32, O);
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let two = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let init_null = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4501),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4501),
            },
            JS_VAL,
            O,
        );

        let outer_hdr = b.block();
        let guard_bb = b.block();
        let body_pre = b.block();
        let inner_hdr = b.block();
        let inner_body = b.block();
        let merge_bb = b.block();
        let exit_bb = b.block();

        let id = b.block_param(outer_hdr, U32, O);
        let last = b.block_param(outer_hdr, JS_VAL, O);
        let j = b.block_param(inner_hdr, U32, O);

        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: outer_hdr,
                args: vec![zero, init_null],
            }),
        );
        let outer_done = b.op(
            outer_hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: id,
                r: n,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            outer_hdr,
            RTerm::Switch {
                scrut: outer_done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit_bb),
                }],
                default: BlockTarget::bare(guard_bb),
            },
        );

        // `guard_bb`: allocate empty `entries = []`, test `is_open = (expanded == id)`.
        let entries = b.op(
            guard_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4502),
                    link_name: env.s_arrlit,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_arrlit, 4502),
            },
            JS_VAL,
            O,
        );
        let is_open = b.op(
            guard_bb,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: expanded,
                r: id,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            guard_bb,
            RTerm::Switch {
                scrut: is_open,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(body_pre),
                }],
                default: BlockTarget::bare(merge_bb),
            },
        );

        // `body_pre` -> inner loop pushing child spans into `entries`.
        b.terminate(
            body_pre,
            RTerm::Goto(BlockTarget {
                block: inner_hdr,
                args: vec![zero],
            }),
        );
        let inner_done = b.op(
            inner_hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: j,
                r: two,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            inner_hdr,
            RTerm::Switch {
                scrut: inner_done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(merge_bb),
                }],
                default: BlockTarget::bare(inner_body),
            },
        );
        let k_ch_i = b.op(
            inner_body,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let ch_props = b.op(
            inner_body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4503),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch_i, child_val],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4503),
            },
            JS_VAL,
            O,
        );
        let ch_null = b.op(
            inner_body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4504),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4504),
            },
            JS_VAL,
            O,
        );
        let ch_el = env.emit_react_el(&mut b, inner_body, env.s_span, ch_null, ch_props, 4505);
        let _push = b.op(
            inner_body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4507),
                    link_name: env.s_arr_push,
                },
                args: vec![entries, ch_el],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(env.push_bytes)),
            },
            UNIT,
            O,
        );
        let j_next = b.op(
            inner_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: j,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            inner_body,
            RTerm::Goto(BlockTarget {
                block: inner_hdr,
                args: vec![j_next],
            }),
        );

        // `merge_bb`: build keyed `<div>` using `entries`.
        let k_ch = b.op(
            merge_bb,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let props = b.op(
            merge_bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4508),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, entries],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4508),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, merge_bb, env.s_div, id, props, 4509);
        let id_next = b.op(
            merge_bb,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: id,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            merge_bb,
            RTerm::Goto(BlockTarget {
                block: outer_hdr,
                args: vec![id_next, el],
            }),
        );
        b.terminate(exit_bb, RTerm::Return(Some(last)));

        env.add_fn(
            "render_tree",
            d_tree,
            vec![U32, U32, U32],
            JS_VAL,
            b.finish(),
            &[],
        );
    }

    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_app,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, O);
        let expanded = b.param(U32, O);
        let child_val = b.param(U32, O);
        let _c = env.emit_c0(&mut b, e, 4520);
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_tree,
                        instantiation: 0,
                    },
                    link_name: s_tree,
                },
                args: vec![n, expanded, child_val],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        env.add_fn(
            "TreeApp",
            d_app,
            vec![U32, U32, U32],
            JS_VAL,
            b.finish(),
            &["render_tree"],
        );
    }

    let heap = HeapPlan::default();
    let (touched, counts) = env.run_keyed(&heap);
    assert!(touched.contains(&JsName::from("render_tree")));
    assert_eq!(counts.get(&JsName::from("TreeApp")), Some(&1));

    let tf = env.funcs[&JsName::from("render_tree")].as_ref().unwrap();
    let tins = env.table[&JsName::from("render_tree")]
        .jir
        .interns()
        .unwrap();
    let expanded_param = tf.blocks[RBlockId(0)].params[1];

    // `guard_bb` is RBlockId(2); empty `ArrLit([])` MUST have been sunk out of `guard_bb`!
    let alloc_still_in_guard = tf.blocks[RBlockId(2)].plain_ops.iter().any(|op| {
        call_host_intrinsic(op, tins) == Some(HostIntrinsic::ArrLit)
            && matches!(&op.kind, OpKind::Call { args, .. } if args.is_empty())
    });
    assert!(
        !alloc_still_in_guard,
        "empty ArrLit([]) must be sunk out of guard_bb into miss_bb"
    );

    // `expanded` MUST NOT appear in any `StrictEq` dep check!
    let expanded_in_dep_cmp = tf.blocks.iter().flat_map(|blk| blk.all_ops()).any(|op| {
        call_host_intrinsic(op, tins) == Some(HostIntrinsic::StrictEq)
            && matches!(&op.kind, OpKind::Call { args, .. } if args.contains(&expanded_param))
    });
    assert!(
        !expanded_in_dep_cmp,
        "guard input `expanded` must NOT leak into keyed StrictEq deps (narrowed to 1-bit bool cond)"
    );

    // A synthetic `cond_join_bb` with a single `BOOL` param must receive `true`/`false` from `guard_bb`.
    let has_bool_cond_join = tf.blocks.iter().any(|blk| {
        blk.params.len() == 1
            && tf.values[blk.params[0]].ty == BOOL
            && matches!(blk.term, RTerm::Goto(ref t) if t.block == RBlockId(6))
    });
    assert!(
        has_bool_cond_join,
        "cond_join_bb(cond_val: bool) -> merge_bb must be inserted for guarded SESE sinking"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies B4 peer element-producer callee discovery ($iH + $b1 list-filter-map pattern)"
)]
fn keyed_peer_element_producer_callee_both_instrumented() {
    let mut env = KeyedPhase2Env::new();
    let s_iter0 = env.interns.intern_str("iter_next_0");
    let s_build_el = env.interns.intern_str("build_el");
    let s_spec = env.interns.intern_str("spec_from_iter_nested");

    let d_iter0 = DefinitionId {
        crate_id: 46,
        local_hash: 1,
    };
    let d_build = DefinitionId {
        crate_id: 46,
        local_hash: 2,
    };
    let d_spec = DefinitionId {
        crate_id: 46,
        local_hash: 3,
    };
    let d_app = DefinitionId {
        crate_id: 46,
        local_hash: 4,
    };

    // 1. Peer 0th element producer `iter_next_0(id: u32, theme: u32) -> Element` (keyed ObjLit!).
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_iter0,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let id = b.param(U32, O);
        let theme = b.param(U32, O);
        let k_ch = b.op(
            e,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let k_cls = b.op(
            e,
            OpKind::Const(ConstTree::Str(env.s_k_class)),
            env.ref_str,
            O,
        );
        let props = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4601),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, theme, k_cls, id],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4601),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, e, env.s_li, id, props, 4602);
        b.terminate(e, RTerm::Return(Some(el)));
        env.add_fn(
            "iter_next_0",
            d_iter0,
            vec![U32, U32],
            JS_VAL,
            b.finish(),
            &[],
        );
    }

    // 2. Non-keyed element builder `build_el(theme: u32) -> Element` (used as `el_val` of InlinePropSet).
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_build,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let theme = b.param(U32, O);
        let k_ch = b.op(
            e,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let props = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4605),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, theme],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4605),
            },
            JS_VAL,
            O,
        );
        let v_null = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4606),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4606),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, e, env.s_li, v_null, props, 4607);
        b.terminate(e, RTerm::Return(Some(el)));
        env.add_fn("build_el", d_build, vec![U32], JS_VAL, b.finish(), &[]);
    }

    // 3. `spec_from_iter_nested(n: u32, theme: u32)` calls peeled 0th `iter_next_0(0, theme)` BEFORE
    //    its own loop containing an `InlinePropSet(build_el(theme), "key", i)` keyed site!
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_spec,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, O);
        let theme = b.param(U32, O);
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let first_el = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_iter0,
                        instantiation: 0,
                    },
                    link_name: s_iter0,
                },
                args: vec![zero, theme],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let i = b.block_param(hdr, U32, O);
        let last = b.block_param(hdr, JS_VAL, O);
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![one, first_el],
            }),
        );
        let done = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: i,
                r: n,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit),
                }],
                default: BlockTarget::bare(body),
            },
        );
        let el = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_build,
                        instantiation: 0,
                    },
                    link_name: s_build_el,
                },
                args: vec![theme],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let k_key = b.op(
            body,
            OpKind::Const(ConstTree::Str(env.s_k_key)),
            env.ref_str,
            O,
        );
        let _ps = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4610),
                    link_name: env.s_propset,
                },
                args: vec![el, k_key, i],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_propset, 4610),
            },
            UNIT,
            O,
        );
        let nxt = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![nxt, el],
            }),
        );
        b.terminate(exit, RTerm::Return(Some(last)));
        env.add_fn(
            "spec_from_iter_nested",
            d_spec,
            vec![U32, U32],
            JS_VAL,
            b.finish(),
            &["iter_next_0", "build_el"],
        );
    }

    // 4. `FilterMapComp(n: u32, theme: u32)` with `c(0)` calling `spec_from_iter_nested`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_app,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, O);
        let theme = b.param(U32, O);
        let _c = env.emit_c0(&mut b, e, 4620);
        let res = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_spec,
                        instantiation: 0,
                    },
                    link_name: s_spec,
                },
                args: vec![n, theme],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(res)));
        env.add_fn(
            "FilterMapComp",
            d_app,
            vec![U32, U32],
            JS_VAL,
            b.finish(),
            &["spec_from_iter_nested"],
        );
    }

    let heap = HeapPlan::default();
    let (touched, counts) = env.run_keyed(&heap);
    assert_eq!(counts.get(&JsName::from("FilterMapComp")), Some(&1));
    assert!(
        touched.contains(&JsName::from("spec_from_iter_nested")),
        "$iH loop site must be instrumented"
    );
    assert!(
        touched.contains(&JsName::from("iter_next_0")),
        "peeled 0th peer element-producer callee $b1 must ALSO enter active_site_fns and be instrumented"
    );

    for fname in ["spec_from_iter_nested", "iter_next_0"] {
        let f = env.funcs[&JsName::from(fname)].as_ref().unwrap();
        let ins = env.table[&JsName::from(fname)].jir.interns().unwrap();
        assert_eq!(
            count_extern_method(f, ins, "get"),
            1,
            "{fname} must share $kc[0] with Map.get"
        );
        assert_eq!(
            count_extern_method(f, ins, "set"),
            1,
            "{fname} must share $kc[0] with Map.set"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies default react-vdom ReactArtifactReport attribution across exported wrappers, inlined duplicates, 0-scope exports, non-React exports, and registered children"
)]
fn vdom_react_report_attributes_exported_wrappers_dedups_inlined_and_names_children() {
    let mut env = KeyedPhase2Env::new();
    let s_analytics_inner = env.interns.intern_str("analytics_inner");
    let s_reg_raw = env.interns.intern_str("register_component_raw");
    let s_field_body = env.interns.intern_str("field_body");
    let s_cb1 = env
        .interns
        .intern_str(HostIntrinsic::Callback1.section_name());
    let s_display_name = env.interns.intern_str("displayName");
    let s_refresh_reg = env.interns.intern_str("__miresRefreshRegister");
    let s_field_label = env.interns.intern_str("Field");
    let s_field_id = env.interns.intern_str("app::form::Field");

    let d_analytics = DefinitionId {
        crate_id: 48,
        local_hash: 1,
    };
    let d_analytics_inner = DefinitionId {
        crate_id: 48,
        local_hash: 2,
    };
    let d_sheet = DefinitionId {
        crate_id: 48,
        local_hash: 3,
    };
    let d_sheet_dead = DefinitionId {
        crate_id: 48,
        local_hash: 4,
    };
    let d_badge = DefinitionId {
        crate_id: 48,
        local_hash: 5,
    };
    let d_math = DefinitionId {
        crate_id: 48,
        local_hash: 6,
    };
    let d_non_react = DefinitionId {
        crate_id: 48,
        local_hash: 7,
    };
    let d_reg_raw = DefinitionId {
        crate_id: 48,
        local_hash: 8,
    };
    let d_field_clos = DefinitionId {
        crate_id: 48,
        local_hash: 9,
    };
    let d_field_body = DefinitionId {
        crate_id: 48,
        local_hash: 10,
    };

    // Closure type for `field_clos` passed via `Callback1` to `register_component_raw`.
    let field_clos_ty = TypeId(2460);
    env.interns.intern_type(TypeDescriptor {
        id: field_clos_ty,
        name: None,
        kind: TypeKind::Closure {
            def: d_field_clos,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(field_clos_ty),
    });

    let mk_dts = |ret: &str| mires_object::dts::Dts {
        params: Vec::new(),
        ret: ret.to_owned(),
        types: BTreeMap::new(),
        type_imports: BTreeSet::new(),
        rust: String::new(),
        throws: None,
        docs: Vec::new(),
    };

    // 1. `register_component_raw(fn_val, name, id, dom_eligible) -> JsValue`
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_reg_raw,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![JS_VAL, env.ref_str, env.ref_str, BOOL], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let fn_val = b.param(JS_VAL, O);
        let _n = b.param(env.ref_str, O);
        let _id = b.param(env.ref_str, O);
        let _elig = b.param(BOOL, O);
        let _dn = b.op(
            e,
            OpKind::Const(ConstTree::Str(s_display_name)),
            env.ref_str,
            O,
        );
        let _rr = b.op(
            e,
            OpKind::Const(ConstTree::Str(s_refresh_reg)),
            env.ref_str,
            O,
        );
        b.terminate(e, RTerm::Return(Some(fn_val)));
        env.add_fn(
            "register_component_raw",
            d_reg_raw,
            vec![JS_VAL, env.ref_str, env.ref_str, BOOL],
            JS_VAL,
            b.finish(),
            &[],
        );
    }

    // Helper to build a `c(0)` component body with one memoizable `<div>` scope.
    let build_c0_body = |env: &KeyedPhase2Env, def: DefinitionId, salt: u64| -> Func {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: def,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let p = b.param(U32, O);
        let _c = env.emit_c0(&mut b, e, salt);
        let k_ch = b.op(
            e,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let props = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(salt + 1),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, p],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, salt + 2),
            },
            JS_VAL,
            O,
        );
        let null_k = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(salt + 3),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, salt + 4),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, e, env.s_div, null_k, props, salt + 10);
        b.terminate(e, RTerm::Return(Some(el)));
        b.finish()
    };

    // 2. Registered child: `field_body` (with `c(0)`) <- `field_clos` (registration closure).
    {
        let f = build_c0_body(&env, d_field_body, 4810);
        env.add_fn("field_body", d_field_body, vec![U32], JS_VAL, f, &[]);
        env.table
            .get_mut(&JsName::from("field_body"))
            .unwrap()
            .debug_path = "app::form::Field".to_owned();
    }
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_field_clos,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![field_clos_ty, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let _env = b.param(field_clos_ty, O);
        let p = b.param(U32, O);
        let r = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_field_body,
                        instantiation: 0,
                    },
                    link_name: s_field_body,
                },
                args: vec![p],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(r)));
        env.add_fn(
            "field_clos",
            d_field_clos,
            vec![field_clos_ty, U32],
            JS_VAL,
            b.finish(),
            &["field_body"],
        );
        // Real JIR-R keys closure `ItemId`s by `instantiation = closure_ty.0`.
        let clos_entry = env
            .item_map
            .get(&ItemId {
                definition: d_field_clos,
                instantiation: 0,
            })
            .cloned()
            .unwrap();
        env.item_map.insert(
            ItemId {
                definition: d_field_clos,
                instantiation: field_clos_ty.0,
            },
            clos_entry,
        );
    }

    // 3. Exported wrapper `Analytics` -> internal `analytics_inner` (also registers `Field`).
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_analytics_inner,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let p = b.param(U32, O);
        let _c = env.emit_c0(&mut b, e, 4820);
        let clos_agg = b.op(
            e,
            OpKind::Aggregate {
                ty: field_clos_ty,
                variant: 0,
                active_field: None,
                fields: vec![],
            },
            field_clos_ty,
            O,
        );
        let cb = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4821),
                    link_name: s_cb1,
                },
                args: vec![clos_agg],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(s_cb1, 4822),
            },
            JS_VAL,
            O,
        );
        let lbl = b.op(
            e,
            OpKind::Const(ConstTree::Str(s_field_label)),
            env.ref_str,
            O,
        );
        let fid = b.op(e, OpKind::Const(ConstTree::Str(s_field_id)), env.ref_str, O);
        let tr = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            BOOL,
            O,
        );
        let field_ctor = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_reg_raw,
                        instantiation: 0,
                    },
                    link_name: s_reg_raw,
                },
                args: vec![cb, lbl, fid, tr],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let k_ch = b.op(
            e,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let props = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4823),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, p],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4824),
            },
            JS_VAL,
            O,
        );
        let null_k = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4825),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4826),
            },
            JS_VAL,
            O,
        );
        let _keep_ctor = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4827),
                    link_name: env.s_arrlit,
                },
                args: vec![field_ctor],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_arrlit, 4828),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, e, env.s_div, null_k, props, 4830);
        b.terminate(e, RTerm::Return(Some(el)));
        env.add_fn(
            "analytics_inner",
            d_analytics_inner,
            vec![U32],
            JS_VAL,
            b.finish(),
            &["register_component_raw", "field_clos"],
        );
        env.table
            .get_mut(&JsName::from("analytics_inner"))
            .unwrap()
            .debug_path = "analytics::_::__mires_export_Analytics".to_owned();
    }
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_analytics,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let p = b.param(U32, O);
        let r = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_analytics_inner,
                        instantiation: 0,
                    },
                    link_name: s_analytics_inner,
                },
                args: vec![p],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(r)));
        env.add_fn(
            "Analytics",
            d_analytics,
            vec![U32],
            JS_VAL,
            b.finish(),
            &["analytics_inner"],
        );
        let item = env.table.get_mut(&JsName::from("Analytics")).unwrap();
        item.linkage = Linkage::exported(JsName::from("Analytics"));
        item.dts = Some(mk_dts("React.ReactElement"));
    }

    // 4. Inlined exported root `Sheet` + dead pre-inline internal copy `sheet_dead` still in `live`.
    {
        let f = build_c0_body(&env, d_sheet, 4840);
        env.add_fn("Sheet", d_sheet, vec![U32], JS_VAL, f, &[]);
        let item = env.table.get_mut(&JsName::from("Sheet")).unwrap();
        item.linkage = Linkage::exported(JsName::from("Sheet"));
        item.dts = Some(mk_dts("React.ReactElement"));
    }
    {
        let f = build_c0_body(&env, d_sheet_dead, 4850);
        env.add_fn("sheet_dead", d_sheet_dead, vec![U32], JS_VAL, f, &[]);
        env.table
            .get_mut(&JsName::from("sheet_dead"))
            .unwrap()
            .debug_path = "sheet::_::__mires_export_Sheet".to_owned();
    }

    // 5. Exported React component `Badge` with 0 memo scopes (no `c(0)`).
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_badge,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let p = b.param(U32, O);
        let k_ch = b.op(
            e,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let props = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4861),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, p],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4862),
            },
            JS_VAL,
            O,
        );
        let null_k = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4863),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4864),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, e, env.s_span, null_k, props, 4865);
        b.terminate(e, RTerm::Return(Some(el)));
        env.add_fn("Badge", d_badge, vec![U32], JS_VAL, b.finish(), &[]);
        let item = env.table.get_mut(&JsName::from("Badge")).unwrap();
        item.linkage = Linkage::exported(JsName::from("Badge"));
        item.dts = Some(mk_dts("React.ReactElement"));
    }

    // 6. Non-React `#[js_export]` items (must NOT appear in React report).
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_math,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32], U32),
        );
        let e = FuncBuilder::ENTRY;
        let x = b.param(U32, O);
        b.terminate(e, RTerm::Return(Some(x)));
        env.add_fn("helper_math", d_math, vec![U32], U32, b.finish(), &[]);
        let item = env.table.get_mut(&JsName::from("helper_math")).unwrap();
        item.linkage = Linkage::exported(JsName::from("helper_math"));
        item.dts = Some(mk_dts("number"));
    }
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_non_react,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![JS_VAL], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let x = b.param(JS_VAL, O);
        b.terminate(e, RTerm::Return(Some(x)));
        env.add_fn(
            "opaque_non_react",
            d_non_react,
            vec![JS_VAL],
            JS_VAL,
            b.finish(),
            &[],
        );
        let item = env
            .table
            .get_mut(&JsName::from("opaque_non_react"))
            .unwrap();
        item.linkage = Linkage::exported(JsName::from("opaque_non_react"));
        item.dts = Some(mk_dts("MyHandle"));
    }

    let heap = native_heap_plan();
    let outcome = super::run(
        &mut env.table,
        &mut env.funcs,
        &env.live,
        &env.item_map,
        &heap,
    );
    let report = outcome
        .report
        .expect("default react-vdom mode must emit ReactArtifactReport");
    assert!(!report.browser_dom_only);

    let summary: Vec<(&str, ReactComponentRole, ReactRenderer, bool)> = report
        .components
        .iter()
        .map(|c| (c.name.as_str(), c.role, c.renderer, c.memo_scopes > 0))
        .collect();
    assert_eq!(
        summary,
        vec![
            ("Analytics", ReactComponentRole::ExportedRoot, ReactRenderer::ReactVdom, true),
            ("Badge", ReactComponentRole::ExportedRoot, ReactRenderer::ReactVdom, false),
            ("Sheet", ReactComponentRole::ExportedRoot, ReactRenderer::ReactVdom, true),
            ("Field", ReactComponentRole::InternalChild, ReactRenderer::ReactVdom, true),
        ],
        "vdom report must attribute exported wrappers once, drop dead pre-inline copies, include 0-scope exports, exclude non-React exports, and keep clean registered child names: {summary:#?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Form 2 SESE keyed-callee child-list memoization with rustc String { vec: Vec<u8> }, post-exit CellAlloc, hoisted Once, Assert, pure Intrinsic, cold panic/unwind blocks, and VecArr"
)]
fn keyed_callee_nested_token_loop_handles_rustc_string_cold_blocks_and_post_exit_cells() {
    let mut env = KeyedPhase2Env::new();
    let s_editor_line = env.interns.intern_str("EditorLine");
    let s_next_tok = env.interns.intern_str("iter_next_tok");
    let s_render_lines = env.interns.intern_str("render_editor_lines");
    let s_once = env.interns.intern_str(HostIntrinsic::Once.section_name());
    let s_assume = env.interns.intern_str("assume");
    let s_warning = env.interns.intern_str("warning");
    let s_error = env.interns.intern_str("error");
    let s_ok = env.interns.intern_str("ok");

    // Real rustc `alloc::string::String` layout: field 0 is `Vec<u8>` (NOT `is_direct_strict_eq_slot_ty`),
    // forcing `materialize_keyed_dep` to project `.s` via `RawToJs` + `PropGet("s")`.
    let vec_u8_ty = TypeId(2470);
    let rustc_str_ty = TypeId(2471);
    let mut_ref_u32_ty = TypeId(2472);
    let plain_js = |id: TypeId, indirect: bool, clone: bool| JsFacts {
        is_indirect: indirect,
        needs_clone: clone,
        ..JsFacts::plain(id)
    };
    let s_vec = env.interns.intern_str("Vec");
    let s_string = env.interns.intern_str("String");
    let mut vec_u8_desc = TypeDescriptor {
        id: vec_u8_ty,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 49,
                local_hash: 100,
            },
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(vec_u8_ty, true, true),
    };
    vec_u8_desc.layout.drop = crate::jir::types::DropKind::Own;
    env.interns.intern_type(vec_u8_desc);

    let mut rustc_str_desc = TypeDescriptor {
        id: rustc_str_ty,
        name: Some(s_string),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 49,
                local_hash: 101,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_string,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: vec_u8_ty,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(rustc_str_ty, true, true),
    };
    rustc_str_desc.layout.drop = crate::jir::types::DropKind::Own;
    env.interns.intern_type(rustc_str_desc);

    env.interns.intern_type(TypeDescriptor {
        id: mut_ref_u32_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(mut_ref_u32_ty, false, false),
    });

    let d_next_tok = DefinitionId {
        crate_id: 49,
        local_hash: 1,
    };
    let d_editor_line = DefinitionId {
        crate_id: 49,
        local_hash: 2,
    };
    let d_render_lines = DefinitionId {
        crate_id: 49,
        local_hash: 3,
    };
    let d_app = DefinitionId {
        crate_id: 49,
        local_hash: 4,
    };

    // 1. `iter_next_tok(state: &mut u32, text_str: &str) -> JsValue` (arg_mut_pure JSX helper!)
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_next_tok,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![mut_ref_u32_ty, env.ref_str], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let st = b.param(mut_ref_u32_ty, O);
        let txt = b.param(env.ref_str, O);
        let cur = b.op(e, OpKind::Deref(st), U32, O);
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let nxt = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: cur,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.effect(e, OpKind::StoreThrough { ptr: st, v: nxt }, O);
        let k_ch = b.op(
            e,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let props = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4901),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, txt],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4902),
            },
            JS_VAL,
            O,
        );
        let el = env.emit_react_el(&mut b, e, env.s_span, cur, props, 4903);
        b.terminate(e, RTerm::Return(Some(el)));
        env.add_fn(
            "iter_next_tok",
            d_next_tok,
            vec![mut_ref_u32_ty, env.ref_str],
            JS_VAL,
            b.finish(),
            &[],
        );
    }

    // 2. `EditorLine(text: String, severity: u32) -> JsValue`:
    //    - Entry block allocates `c_post` (used AFTER `exit_bb` for severity class) AND `c_iter`
    //      (used ONLY inside `R` + unwind block), runs `Once` leaf used AFTER `exit_bb`, runs
    //      `Assert` + `Intrinsic("assume")`, and ends in `Invoke(iter_next_tok(&mut c_iter, &text))`
    //      whose unwind block drops `c_iter` and throws!
    //    - Loop has a cold bounds-check panic block (`!can_reach_ret`, `RTerm::Unreachable`) and
    //      pushes `<span>` tokens into `Vec<Element>`, merging at `exit_bb(tokens: Vec<Element>)`.
    //    - After `exit_bb`: `switch(severity)` writes `c_post`, calls `VecArr(tokens)`, wraps in
    //      `<div className={class}>{tokens_arr}</div>`!
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_editor_line,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![rustc_str_ty, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let bb_after_first = b.block();
        let bb_unwind = b.block();
        let bb_empty = b.block();
        let bb_nonempty = b.block();
        let bb_loop_hdr = b.block();
        let bb_loop_body = b.block();
        let bb_cold_panic = b.block();
        let bb_exit = b.block();
        let bb_sev_warn = b.block();
        let bb_sev_err = b.block();
        let bb_sev_ok = b.block();
        let bb_div = b.block();

        let text = b.param(rustc_str_ty, O);
        let severity = b.param(U32, O);

        let c_post = b.cell(env.ref_str, false, O);
        let c_iter = b.cell(U32, false, O);
        b.effect(e, OpKind::CellAlloc(c_post), O);
        b.effect(e, OpKind::CellAlloc(c_iter), O);

        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.effect(
            e,
            OpKind::CellStore {
                cell: c_iter,
                v: zero,
            },
            O,
        );
        let txt_str = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4910),
                    link_name: env.s_std_op,
                },
                args: vec![text],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StringAsStr),
            },
            env.ref_str,
            O,
        );
        // Hoisted pure `Once` interleaved in `entry_bb` and used AFTER `exit_bb`.
        let once_tag = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4911),
                    link_name: s_once,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(s_once, 4912),
            },
            JS_VAL,
            O,
        );
        let tr = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            BOOL,
            O,
        );
        b.effect(
            e,
            OpKind::Assert {
                cond: tr,
                expected: true,
                msg: crate::jir::repr::RAssertMessage::BoundsCheck {
                    length: zero,
                    index: zero,
                },
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.effect(
            e,
            OpKind::Intrinsic {
                name: s_assume,
                args: vec![tr],
                types: vec![],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            O,
        );
        let iter_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_iter),
                path: vec![],
                mutable: true,
            },
            mut_ref_u32_ty,
            O,
        );
        let first_tok = b.invoke_op(
            e,
            crate::jir::repr::CallLikeThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_next_tok,
                        instantiation: 0,
                    },
                    link_name: s_next_tok,
                },
                args: vec![iter_ref, txt_str],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
            BlockTarget::bare(bb_after_first),
            BlockTarget::bare(bb_unwind),
        );

        // `bb_unwind`: private cold unwind block (`!can_reach_ret`) dropping `c_iter`.
        b.effect(
            bb_unwind,
            OpKind::Drop {
                root: Root::Cell(c_iter),
                path: vec![],
                glue: DropGlue::None,
            },
            O,
        );
        let err_v = b.op(
            bb_unwind,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(bb_unwind, RTerm::Throw(Some(err_v)));

        // `bb_after_first`: branch empty vs nonempty based on `c_iter == 0`.
        let cur_cnt = b.op(bb_after_first, OpKind::CellLoad(c_iter), U32, O);
        let is_zero = b.op(
            bb_after_first,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: cur_cnt,
                r: zero,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            bb_after_first,
            RTerm::Switch {
                scrut: is_zero,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(bb_empty),
                }],
                default: BlockTarget::bare(bb_nonempty),
            },
        );

        // `bb_empty`: build empty `Vec<Element>` -> `bb_exit(empty_vec)`.
        let empty_vec = b.op(
            bb_empty,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4913),
                    link_name: env.s_std_op,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecNew),
            },
            env.native_vec_el_ty,
            O,
        );
        b.terminate(
            bb_empty,
            RTerm::Goto(BlockTarget {
                block: bb_exit,
                args: vec![empty_vec],
            }),
        );

        // `bb_nonempty`: allocate `Vec<Element>`, push `first_tok`, enter loop.
        let vec_v = b.op(
            bb_nonempty,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4914),
                    link_name: env.s_std_op,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecNew),
            },
            env.native_vec_el_ty,
            O,
        );
        let vref0 = b.op(
            bb_nonempty,
            OpKind::BorrowView {
                root: Root::Value(vec_v),
                path: vec![],
                mutable: true,
            },
            env.mut_ref_vec_el_ty,
            O,
        );
        b.effect(
            bb_nonempty,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4915),
                    link_name: env.s_std_op,
                },
                args: vec![vref0, first_tok],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            O,
        );
        let one = b.op(
            bb_nonempty,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(
            bb_nonempty,
            RTerm::Goto(BlockTarget {
                block: bb_loop_hdr,
                args: vec![one],
            }),
        );

        // `bb_loop_hdr(i)`: 0 => cold panic (unreachable!), 4 => exit(vec_v), else => loop_body.
        let i = b.block_param(bb_loop_hdr, U32, O);
        b.terminate(
            bb_loop_hdr,
            RTerm::Switch {
                scrut: i,
                scrut_ty: U32,
                cases: vec![
                    SwitchCase {
                        value: 0,
                        target: BlockTarget::bare(bb_cold_panic),
                    },
                    SwitchCase {
                        value: 4,
                        target: BlockTarget {
                            block: bb_exit,
                            args: vec![vec_v],
                        },
                    },
                ],
                default: BlockTarget::bare(bb_loop_body),
            },
        );
        b.terminate(bb_cold_panic, RTerm::Unreachable);

        // `bb_loop_body`: create `<span>`, push to `vec_v`, increment `i`.
        let k_ch = b.op(
            bb_loop_body,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let sp_props = b.op(
            bb_loop_body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4916),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, txt_str],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4917),
            },
            JS_VAL,
            O,
        );
        let sp = env.emit_react_el(&mut b, bb_loop_body, env.s_span, i, sp_props, 4918);
        let vref1 = b.op(
            bb_loop_body,
            OpKind::BorrowView {
                root: Root::Value(vec_v),
                path: vec![],
                mutable: true,
            },
            env.mut_ref_vec_el_ty,
            O,
        );
        b.effect(
            bb_loop_body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4920),
                    link_name: env.s_std_op,
                },
                args: vec![vref1, sp],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            O,
        );
        let i_next = b.op(
            bb_loop_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            bb_loop_body,
            RTerm::Goto(BlockTarget {
                block: bb_loop_hdr,
                args: vec![i_next],
            }),
        );

        // `bb_exit(tokens: Vec<Element>)`: switch on `severity`, store into `c_post`, build `<div>`.
        let tokens = b.block_param(bb_exit, env.native_vec_el_ty, O);
        b.terminate(
            bb_exit,
            RTerm::Switch {
                scrut: severity,
                scrut_ty: U32,
                cases: vec![
                    SwitchCase {
                        value: 1,
                        target: BlockTarget::bare(bb_sev_warn),
                    },
                    SwitchCase {
                        value: 2,
                        target: BlockTarget::bare(bb_sev_err),
                    },
                ],
                default: BlockTarget::bare(bb_sev_ok),
            },
        );
        let s_w = b.op(
            bb_sev_warn,
            OpKind::Const(ConstTree::Str(s_warning)),
            env.ref_str,
            O,
        );
        b.effect(
            bb_sev_warn,
            OpKind::CellStore {
                cell: c_post,
                v: s_w,
            },
            O,
        );
        b.terminate(bb_sev_warn, RTerm::Goto(BlockTarget::bare(bb_div)));

        let s_e = b.op(
            bb_sev_err,
            OpKind::Const(ConstTree::Str(s_error)),
            env.ref_str,
            O,
        );
        b.effect(
            bb_sev_err,
            OpKind::CellStore {
                cell: c_post,
                v: s_e,
            },
            O,
        );
        b.terminate(bb_sev_err, RTerm::Goto(BlockTarget::bare(bb_div)));

        let s_o = b.op(
            bb_sev_ok,
            OpKind::Const(ConstTree::Str(s_ok)),
            env.ref_str,
            O,
        );
        b.effect(
            bb_sev_ok,
            OpKind::CellStore {
                cell: c_post,
                v: s_o,
            },
            O,
        );
        b.terminate(bb_sev_ok, RTerm::Goto(BlockTarget::bare(bb_div)));

        let cls = b.op(bb_div, OpKind::CellLoad(c_post), env.ref_str, O);
        let tokens_arr = b.op(
            bb_div,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4925),
                    link_name: env.s_vecarr,
                },
                args: vec![tokens],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_vecarr, 4926),
            },
            JS_VAL,
            O,
        );
        let k_cls = b.op(
            bb_div,
            OpKind::Const(ConstTree::Str(env.s_k_class)),
            env.ref_str,
            O,
        );
        let k_ch_d = b.op(
            bb_div,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let d_props = b.op(
            bb_div,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4927),
                    link_name: env.s_objlit,
                },
                args: vec![k_cls, cls, k_ch_d, tokens_arr],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4928),
            },
            JS_VAL,
            O,
        );
        let k_typeof = b.op(
            bb_div,
            OpKind::Const(ConstTree::Str(env.s_k_typeof)),
            env.ref_str,
            O,
        );
        let k_type = b.op(
            bb_div,
            OpKind::Const(ConstTree::Str(env.s_k_type)),
            env.ref_str,
            O,
        );
        let v_div = b.op(
            bb_div,
            OpKind::Const(ConstTree::Str(env.s_div)),
            env.ref_str,
            O,
        );
        let k_key = b.op(
            bb_div,
            OpKind::Const(ConstTree::Str(env.s_k_key)),
            env.ref_str,
            O,
        );
        let k_ref = b.op(
            bb_div,
            OpKind::Const(ConstTree::Str(env.s_k_ref)),
            env.ref_str,
            O,
        );
        let k_props = b.op(
            bb_div,
            OpKind::Const(ConstTree::Str(env.s_k_props)),
            env.ref_str,
            O,
        );
        let v_null = b.op(
            bb_div,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4929),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 4930),
            },
            JS_VAL,
            O,
        );
        let div_el = b.op(
            bb_div,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4931),
                    link_name: env.s_objlit,
                },
                args: vec![
                    k_typeof, once_tag, k_type, v_div, k_key, v_null, k_ref, v_null, k_props,
                    d_props,
                ],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 4932),
            },
            JS_VAL,
            O,
        );
        b.terminate(bb_div, RTerm::Return(Some(div_el)));
        env.add_fn(
            "EditorLine",
            d_editor_line,
            vec![rustc_str_ty, U32],
            JS_VAL,
            b.finish(),
            &["iter_next_tok"],
        );
    }

    // 3. Outer keyed list `render_editor_lines(n: u32, text: String, severity: u32) -> JsValue`
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_render_lines,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, rustc_str_ty, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let n = b.param(U32, O);
        let text = b.param(rustc_str_ty, O);
        let severity = b.param(U32, O);
        let out_arr = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4940),
                    link_name: env.s_arrlit,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_arrlit, 4941),
            },
            JS_VAL,
            O,
        );
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![zero],
            }),
        );

        let idx = b.block_param(hdr, U32, O);
        let done = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: idx,
                r: n,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit),
                }],
                default: BlockTarget::bare(body),
            },
        );
        let el = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_editor_line,
                        instantiation: 0,
                    },
                    link_name: s_editor_line,
                },
                args: vec![text, severity],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let k_key = b.op(
            body,
            OpKind::Const(ConstTree::Str(env.s_k_key)),
            env.ref_str,
            O,
        );
        b.effect(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4942),
                    link_name: env.s_propset,
                },
                args: vec![el, k_key, idx],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_propset, 4943),
            },
            O,
        );
        b.effect(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(4944),
                    link_name: env.s_arr_push,
                },
                args: vec![out_arr, el],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(env.push_bytes)),
            },
            O,
        );
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: idx,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![next],
            }),
        );
        b.terminate(exit, RTerm::Return(Some(out_arr)));
        env.add_fn(
            "render_editor_lines",
            d_render_lines,
            vec![U32, rustc_str_ty, U32],
            JS_VAL,
            b.finish(),
            &["EditorLine"],
        );
    }

    // 4. `EditorApp` owner with `c(0)` calling `render_editor_lines`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_app,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, rustc_str_ty, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, O);
        let text = b.param(rustc_str_ty, O);
        let sev = b.param(U32, O);
        let _c = env.emit_c0(&mut b, e, 4950);
        let list = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_render_lines,
                        instantiation: 0,
                    },
                    link_name: s_render_lines,
                },
                args: vec![n, text, sev],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(list)));
        env.add_fn(
            "EditorApp",
            d_app,
            vec![U32, rustc_str_ty, U32],
            JS_VAL,
            b.finish(),
            &["render_editor_lines"],
        );
    }

    let heap = native_heap_plan();
    let (touched, counts) = env.run_keyed(&heap);
    assert_eq!(counts.get(&JsName::from("EditorApp")), Some(&1));
    assert!(
        touched.contains(&JsName::from("EditorLine")),
        "EditorLine Form 2 SESE token loop must be memoized despite rustc String layout, cold panic/unwind blocks, Assert/Intrinsic, Once, and post-exit CellAlloc"
    );

    // Outer list must allocate a 2-slot `slot_box` (`[text.s, tokens]` — proves NO bogus 2nd scope on `<div>`!).
    let rl_fn = env.funcs[&JsName::from("render_editor_lines")]
        .as_ref()
        .unwrap();
    let rl_ins = env.table[&JsName::from("render_editor_lines")]
        .jir
        .interns()
        .unwrap();
    let has_slot_box_2 = rl_fn.blocks.iter().flat_map(|blk| blk.all_ops()).any(|op| {
        call_host_intrinsic(op, rl_ins) == Some(HostIntrinsic::ArrLit)
            && matches!(&op.kind, OpKind::Call { args, .. } if args.len() == 2)
    });
    assert!(
        has_slot_box_2,
        "render_editor_lines must allocate exact 2-slot slot_box (`[text.s, tokens]`) for EditorLine"
    );

    // `EditorLine` must project `text.s` via `PropGet("s")`, cache `tokens` via `RawToJs`/`RawFromJs`,
    // and NEVER compare against `severity` (`params[1]`).
    let ln_fn = env.funcs[&JsName::from("EditorLine")].as_ref().unwrap();
    let ln_ins = env.table[&JsName::from("EditorLine")]
        .jir
        .interns()
        .unwrap();
    let ln_sev = ln_fn.blocks[RBlockId(0)].params[1];
    let has_propget_s = ln_fn.blocks.iter().flat_map(|blk| blk.all_ops()).any(|op| {
        if call_host_intrinsic(op, ln_ins) != Some(HostIntrinsic::PropGet) {
            return false;
        }
        let OpKind::Call { args, .. } = &op.kind else { return false };
        args.get(1).is_some_and(|&k| {
            ln_fn.blocks.iter().flat_map(|blk| blk.all_ops()).any(|kop| {
                kop.result == Some(k)
                    && matches!(kop.kind, OpKind::Const(ConstTree::Str(sid)) if ln_ins.str(sid) == Some("s"))
            })
        })
    });
    assert!(
        has_propget_s,
        "EditorLine must project rustc String dep via PropGet(\"s\")"
    );
    let checks_sev = ln_fn.blocks.iter().flat_map(|blk| blk.all_ops()).any(|op| {
        call_host_intrinsic(op, ln_ins) == Some(HostIntrinsic::StrictEq)
            && matches!(&op.kind, OpKind::Call { args, .. } if args.contains(&ln_sev))
    });
    assert!(
        !checks_sev,
        "EditorLine Form 2 SESE sub-scope must NOT depend on `severity`"
    );
    // `CellAlloc(c_post)` stays in `RBlockId(0)` (before cache check), while `Invoke` moved out of `RBlockId(0)`.
    assert!(
        matches!(ln_fn.blocks[RBlockId(0)].term, RTerm::Switch { .. }),
        "EditorLine entry block must branch on slot_box before entering token Invoke/loop"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Shape B non-inlined collect_spans fallback to Form 1 sub-scope when Round 1 NestedListPlan is pruned"
)]
fn keyed_callee_non_inlined_collect_falls_back_to_form1_when_nested_list_pruned() {
    let mut env = KeyedPhase2Env::new();
    let s_make_word = env.interns.intern_str("next_word");
    let s_collect = env.interns.intern_str("collect_tokens");
    let s_line = env.interns.intern_str("LineCollect");
    let s_render = env.interns.intern_str("render_collect_lines");

    let mut_ref_u32_ty = TypeId(2480);
    env.interns.intern_type(TypeDescriptor {
        id: mut_ref_u32_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(mut_ref_u32_ty),
    });

    let d_make_word = DefinitionId {
        crate_id: 50,
        local_hash: 0,
    };
    let d_collect = DefinitionId {
        crate_id: 50,
        local_hash: 1,
    };
    let d_line = DefinitionId {
        crate_id: 50,
        local_hash: 2,
    };
    let d_render = DefinitionId {
        crate_id: 50,
        local_hash: 3,
    };
    let d_app = DefinitionId {
        crate_id: 50,
        local_hash: 4,
    };

    // 0. `next_word(cursor: &mut u32, text: String) -> OpaqueUncacheable`: arg_mut_pure iterator
    //    step (like `Split::next(&mut iter) -> &str`) that cannot be absorbed into an inner keyed
    //    `<span>` `miss_bb` and returns an incomparable value, causing Round 1 to fail & prune.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_make_word,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![mut_ref_u32_ty, env.native_str_ty], env.opaque_ty),
        );
        let e = FuncBuilder::ENTRY;
        let cur_ptr = b.param(mut_ref_u32_ty, O);
        let _text = b.param(env.native_str_ty, O);
        let cur = b.op(e, OpKind::Deref(cur_ptr), U32, O);
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let nxt = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: cur,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.effect(
            e,
            OpKind::StoreThrough {
                ptr: cur_ptr,
                v: nxt,
            },
            O,
        );
        let opq = b.op(
            e,
            OpKind::Aggregate {
                ty: env.opaque_ty,
                variant: 0,
                active_field: None,
                fields: vec![cur],
            },
            env.opaque_ty,
            O,
        );
        b.terminate(e, RTerm::Return(Some(opq)));
        env.add_fn(
            "next_word",
            d_make_word,
            vec![mut_ref_u32_ty, env.native_str_ty],
            env.opaque_ty,
            b.finish(),
            &[],
        );
    }

    // 1. `collect_tokens(text: String) -> Vec<Element>`: non-inlined list producer whose inner
    //    keyed `<span>` depends on `next_word(&mut c_cur, text): opaque_ty` (causing Round 1 nested
    //    keyed site to fail and prune!).
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_collect,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![env.native_str_ty], env.native_vec_el_ty),
        );
        let e = FuncBuilder::ENTRY;
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let text = b.param(env.native_str_ty, O);
        let c_cur = b.cell(U32, false, O);
        b.effect(e, OpKind::CellAlloc(c_cur), O);
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.effect(
            e,
            OpKind::CellStore {
                cell: c_cur,
                v: zero,
            },
            O,
        );
        let vec_v = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(5001),
                    link_name: env.s_std_op,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecNew),
            },
            env.native_vec_el_ty,
            O,
        );
        let four = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![zero],
            }),
        );

        let i = b.block_param(hdr, U32, O);
        let done = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: i,
                r: four,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit),
                }],
                default: BlockTarget::bare(body),
            },
        );
        // Inner `<span>` depends on stateful iterator step returning `opaque_ty`, so Round 1 declines.
        let cur_ref = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Cell(c_cur),
                path: vec![],
                mutable: true,
            },
            mut_ref_u32_ty,
            O,
        );
        let opq = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_make_word,
                        instantiation: 0,
                    },
                    link_name: s_make_word,
                },
                args: vec![cur_ref, text],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            env.opaque_ty,
            O,
        );
        let k_ch = b.op(
            body,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let props = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(5002),
                    link_name: env.s_objlit,
                },
                args: vec![k_ch, opq],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 5003),
            },
            JS_VAL,
            O,
        );
        let sp = env.emit_react_el(&mut b, body, env.s_span, i, props, 5004);
        let vref = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(vec_v),
                path: vec![],
                mutable: true,
            },
            env.mut_ref_vec_el_ty,
            O,
        );
        b.effect(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(5005),
                    link_name: env.s_std_op,
                },
                args: vec![vref, sp],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            O,
        );
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![next],
            }),
        );
        b.terminate(exit, RTerm::Return(Some(vec_v)));
        env.add_fn(
            "collect_tokens",
            d_collect,
            vec![env.native_str_ty],
            env.native_vec_el_ty,
            b.finish(),
            &["next_word"],
        );
    }

    // 2. `LineCollect(text: String, severity: u32) -> JsValue`
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_line,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![env.native_str_ty, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let text = b.param(env.native_str_ty, O);
        let severity = b.param(U32, O);
        let tokens = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_collect,
                        instantiation: 0,
                    },
                    link_name: s_collect,
                },
                args: vec![text],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            env.native_vec_el_ty,
            O,
        );
        let tokens_arr = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(5010),
                    link_name: env.s_vecarr,
                },
                args: vec![tokens],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_vecarr, 5011),
            },
            JS_VAL,
            O,
        );
        let k_cls = b.op(
            e,
            OpKind::Const(ConstTree::Str(env.s_k_class)),
            env.ref_str,
            O,
        );
        let k_ch = b.op(
            e,
            OpKind::Const(ConstTree::Str(env.s_k_children)),
            env.ref_str,
            O,
        );
        let props = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(5012),
                    link_name: env.s_objlit,
                },
                args: vec![k_cls, severity, k_ch, tokens_arr],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_objlit, 5013),
            },
            JS_VAL,
            O,
        );
        let null_k = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(5014),
                    link_name: env.s_null,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_null, 5015),
            },
            JS_VAL,
            O,
        );
        let div = env.emit_react_el(&mut b, e, env.s_div, null_k, props, 5016);
        b.terminate(e, RTerm::Return(Some(div)));
        env.add_fn(
            "LineCollect",
            d_line,
            vec![env.native_str_ty, U32],
            JS_VAL,
            b.finish(),
            &["collect_tokens"],
        );
    }

    // 3. Outer keyed list `render_collect_lines` + owner `CollectApp`.
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_render,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, env.native_str_ty, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let n = b.param(U32, O);
        let text = b.param(env.native_str_ty, O);
        let sev = b.param(U32, O);
        let out_arr = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(5020),
                    link_name: env.s_arrlit,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_arrlit, 5021),
            },
            JS_VAL,
            O,
        );
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![zero],
            }),
        );
        let idx = b.block_param(hdr, U32, O);
        let done = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: idx,
                r: n,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit),
                }],
                default: BlockTarget::bare(body),
            },
        );
        let el = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_line,
                        instantiation: 0,
                    },
                    link_name: s_line,
                },
                args: vec![text, sev],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let k_key = b.op(
            body,
            OpKind::Const(ConstTree::Str(env.s_k_key)),
            env.ref_str,
            O,
        );
        b.effect(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(5022),
                    link_name: env.s_propset,
                },
                args: vec![el, k_key, idx],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_propset, 5023),
            },
            O,
        );
        b.effect(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(5024),
                    link_name: env.s_arr_push,
                },
                args: vec![out_arr, el],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(env.push_bytes)),
            },
            O,
        );
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: idx,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![next],
            }),
        );
        b.terminate(exit, RTerm::Return(Some(out_arr)));
        env.add_fn(
            "render_collect_lines",
            d_render,
            vec![U32, env.native_str_ty, U32],
            JS_VAL,
            b.finish(),
            &["LineCollect"],
        );
    }
    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_app,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, env.native_str_ty, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, O);
        let text = b.param(env.native_str_ty, O);
        let sev = b.param(U32, O);
        let _c = env.emit_c0(&mut b, e, 5030);
        let list = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_render,
                        instantiation: 0,
                    },
                    link_name: s_render,
                },
                args: vec![n, text, sev],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(list)));
        env.add_fn(
            "CollectApp",
            d_app,
            vec![U32, env.native_str_ty, U32],
            JS_VAL,
            b.finish(),
            &["render_collect_lines"],
        );
    }

    let heap = native_heap_plan();
    let (touched, counts) = env.run_keyed(&heap);
    assert_eq!(counts.get(&JsName::from("CollectApp")), Some(&1));
    assert!(
        !touched.contains(&JsName::from("collect_tokens")),
        "inner collect_tokens must fail Round 1 so NestedListPlan is pruned"
    );
    assert!(
        touched.contains(&JsName::from("LineCollect")),
        "when Round 1 NestedListPlan is pruned, LineCollect must fall back to Form 1 prop-subset memoization"
    );
    let rc_fn = env.funcs[&JsName::from("render_collect_lines")]
        .as_ref()
        .unwrap();
    let rc_ins = env.table[&JsName::from("render_collect_lines")]
        .jir
        .interns()
        .unwrap();
    let has_slot_box_2 = rc_fn.blocks.iter().flat_map(|blk| blk.all_ops()).any(|op| {
        call_host_intrinsic(op, rc_ins) == Some(HostIntrinsic::ArrLit)
            && matches!(&op.kind, OpKind::Call { args, .. } if args.len() == 2)
    });
    assert!(
        has_slot_box_2,
        "render_collect_lines must allocate exact 2-slot slot_box (`[text.s, tokens]`) after pruning NestedListPlan"
    );
    let ln_fn = env.funcs[&JsName::from("LineCollect")].as_ref().unwrap();
    let ln_ins = env.table[&JsName::from("LineCollect")]
        .jir
        .interns()
        .unwrap();
    let ln_sev = ln_fn.blocks[RBlockId(0)].params[1];
    assert!(
        ln_fn
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .any(|op| { call_host_intrinsic(op, ln_ins) == Some(HostIntrinsic::RawToJs) }),
        "LineCollect must cache Vec<Element> via RawToJs"
    );
    let checks_sev = ln_fn.blocks.iter().flat_map(|blk| blk.all_ops()).any(|op| {
        call_host_intrinsic(op, ln_ins) == Some(HostIntrinsic::StrictEq)
            && matches!(&op.kind, OpKind::Call { args, .. } if args.contains(&ln_sev))
    });
    assert!(
        !checks_sev,
        "LineCollect Form 1 sub-scope must NOT depend on `severity`"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies negative soundness cases: keyed callee sub-scopes reject hooks, external state mutations, and all-param dependencies"
)]
fn keyed_callee_sub_scopes_reject_hooks_side_effects_and_all_param_deps() {
    let mut env = KeyedPhase2Env::new();
    let s_use_state = env.interns.intern_str("useState");
    let use_state_bytes = env
        .interns
        .intern_bytes(&encode_extern("react", "useState"));
    let s_impure_log = env.interns.intern_str("impure_log");
    let impure_log_bytes = env
        .interns
        .intern_bytes(&encode_extern("side_effects", "log"));

    let d_hook_line = DefinitionId {
        crate_id: 51,
        local_hash: 1,
    };
    let d_impure_line = DefinitionId {
        crate_id: 51,
        local_hash: 2,
    };
    let d_all_params_line = DefinitionId {
        crate_id: 51,
        local_hash: 3,
    };
    let d_render_hook = DefinitionId {
        crate_id: 51,
        local_hash: 4,
    };
    let d_render_impure = DefinitionId {
        crate_id: 51,
        local_hash: 5,
    };
    let d_render_all = DefinitionId {
        crate_id: 51,
        local_hash: 6,
    };
    let d_app = DefinitionId {
        crate_id: 51,
        local_hash: 7,
    };

    let s_hook_line = env.interns.intern_str("HookLine");
    let s_impure_line = env.interns.intern_str("ImpureLine");
    let s_all_line = env.interns.intern_str("AllParamsLine");
    let s_render_hook = env.interns.intern_str("render_hook_lines");
    let s_render_impure = env.interns.intern_str("render_impure_lines");
    let s_render_all = env.interns.intern_str("render_all_lines");

    // Helper building a keyed loop calling `callee_name(text, severity)`.
    let add_outer_list = |env: &mut KeyedPhase2Env,
                          list_name: &str,
                          list_def: DefinitionId,
                          callee_name: &str,
                          callee_def: DefinitionId,
                          callee_sid: StrId,
                          salt: u64| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: list_def,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, env.native_str_ty, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();
        let n = b.param(U32, O);
        let text = b.param(env.native_str_ty, O);
        let sev = b.param(U32, O);
        let out_arr = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(salt),
                    link_name: env.s_arrlit,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_arrlit, salt + 1),
            },
            JS_VAL,
            O,
        );
        let zero = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![zero],
            }),
        );
        let idx = b.block_param(hdr, U32, O);
        let done = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: idx,
                r: n,
                ty: U32,
            },
            BOOL,
            O,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: done,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(exit),
                }],
                default: BlockTarget::bare(body),
            },
        );
        let el = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: callee_def,
                        instantiation: 0,
                    },
                    link_name: callee_sid,
                },
                args: vec![text, sev],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let k_key = b.op(
            body,
            OpKind::Const(ConstTree::Str(env.s_k_key)),
            env.ref_str,
            O,
        );
        b.effect(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(salt + 2),
                    link_name: env.s_propset,
                },
                args: vec![el, k_key, idx],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_propset, salt + 3),
            },
            O,
        );
        b.effect(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(salt + 4),
                    link_name: env.s_arr_push,
                },
                args: vec![out_arr, el],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(env.push_bytes)),
            },
            O,
        );
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let next = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: idx,
                r: one,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(
            body,
            RTerm::Goto(BlockTarget {
                block: hdr,
                args: vec![next],
            }),
        );
        b.terminate(exit, RTerm::Return(Some(out_arr)));
        env.add_fn(
            list_name,
            list_def,
            vec![U32, env.native_str_ty, U32],
            JS_VAL,
            b.finish(),
            &[callee_name],
        );
    };

    // Helper building a keyed callee loop with one configurable extra op inside the loop body.
    enum LoopFlavor {
        Hook,
        Impure,
        AllParams,
    }
    let build_neg_callee =
        |env: &KeyedPhase2Env, def: DefinitionId, flavor: LoopFlavor, salt: u64| -> Func {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: def,
                    instantiation: 0,
                },
                KeyedPhase2Env::mk_sig(vec![env.native_str_ty, U32], JS_VAL),
            );
            let e = FuncBuilder::ENTRY;
            let hdr = b.block();
            let body = b.block();
            let exit = b.block();
            let text = b.param(env.native_str_ty, O);
            let sev = b.param(U32, O);

            let vec_v = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(salt),
                        link_name: env.s_std_op,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecNew),
                },
                env.native_vec_el_ty,
                O,
            );
            let zero = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let limit = match flavor {
                LoopFlavor::AllParams => sev,
                LoopFlavor::Hook | LoopFlavor::Impure => b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 3,
                        width: IntWidth::W32,
                    }),
                    U32,
                    O,
                ),
            };
            b.terminate(
                e,
                RTerm::Goto(BlockTarget {
                    block: hdr,
                    args: vec![zero],
                }),
            );

            let i = b.block_param(hdr, U32, O);
            let done = b.op(
                hdr,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: i,
                    r: limit,
                    ty: U32,
                },
                BOOL,
                O,
            );
            b.terminate(
                hdr,
                RTerm::Switch {
                    scrut: done,
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget::bare(exit),
                    }],
                    default: BlockTarget::bare(body),
                },
            );
            match flavor {
                LoopFlavor::Hook => {
                    let _st = b.op(
                        body,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: mk_id(salt + 1),
                                link_name: s_use_state,
                            },
                            args: vec![i],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Host(HostPayload::Extern(use_state_bytes)),
                        },
                        JS_VAL,
                        O,
                    );
                }
                LoopFlavor::Impure => {
                    b.effect(
                        body,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: mk_id(salt + 2),
                                link_name: s_impure_log,
                            },
                            args: vec![i],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Host(HostPayload::Extern(impure_log_bytes)),
                        },
                        O,
                    );
                }
                LoopFlavor::AllParams => {}
            }
            let txt_str = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(salt + 3),
                        link_name: env.s_std_op,
                    },
                    args: vec![text],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StringAsStr),
                },
                env.ref_str,
                O,
            );
            let k_ch = b.op(
                body,
                OpKind::Const(ConstTree::Str(env.s_k_children)),
                env.ref_str,
                O,
            );
            let sp_props = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(salt + 4),
                        link_name: env.s_objlit,
                    },
                    args: vec![k_ch, txt_str],
                    track_caller: CallerLocation::None,
                    semantic: KeyedPhase2Env::mk_marker(env.s_objlit, salt + 5),
                },
                JS_VAL,
                O,
            );
            let sp = env.emit_react_el(&mut b, body, env.s_span, i, sp_props, salt + 6);
            let vref = b.op(
                body,
                OpKind::BorrowView {
                    root: Root::Value(vec_v),
                    path: vec![],
                    mutable: true,
                },
                env.mut_ref_vec_el_ty,
                O,
            );
            b.effect(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(salt + 8),
                        link_name: env.s_std_op,
                    },
                    args: vec![vref, sp],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                },
                O,
            );
            let one = b.op(
                body,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                U32,
                O,
            );
            let next = b.op(
                body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: i,
                    r: one,
                    ty: U32,
                },
                U32,
                O,
            );
            b.terminate(
                body,
                RTerm::Goto(BlockTarget {
                    block: hdr,
                    args: vec![next],
                }),
            );

            let tokens_arr = b.op(
                exit,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(salt + 9),
                        link_name: env.s_vecarr,
                    },
                    args: vec![vec_v],
                    track_caller: CallerLocation::None,
                    semantic: KeyedPhase2Env::mk_marker(env.s_vecarr, salt + 10),
                },
                JS_VAL,
                O,
            );
            let k_cls = b.op(
                exit,
                OpKind::Const(ConstTree::Str(env.s_k_class)),
                env.ref_str,
                O,
            );
            let k_ch2 = b.op(
                exit,
                OpKind::Const(ConstTree::Str(env.s_k_children)),
                env.ref_str,
                O,
            );
            let props = b.op(
                exit,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(salt + 11),
                        link_name: env.s_objlit,
                    },
                    args: vec![k_cls, sev, k_ch2, tokens_arr],
                    track_caller: CallerLocation::None,
                    semantic: KeyedPhase2Env::mk_marker(env.s_objlit, salt + 12),
                },
                JS_VAL,
                O,
            );
            let null_k = b.op(
                exit,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_id(salt + 13),
                        link_name: env.s_null,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: KeyedPhase2Env::mk_marker(env.s_null, salt + 14),
                },
                JS_VAL,
                O,
            );
            let div = env.emit_react_el(&mut b, exit, env.s_div, null_k, props, salt + 15);
            b.terminate(exit, RTerm::Return(Some(div)));
            b.finish()
        };

    let f_hook = build_neg_callee(&env, d_hook_line, LoopFlavor::Hook, 5100);
    env.add_fn(
        "HookLine",
        d_hook_line,
        vec![env.native_str_ty, U32],
        JS_VAL,
        f_hook,
        &[],
    );
    let f_impure = build_neg_callee(&env, d_impure_line, LoopFlavor::Impure, 5120);
    env.add_fn(
        "ImpureLine",
        d_impure_line,
        vec![env.native_str_ty, U32],
        JS_VAL,
        f_impure,
        &[],
    );
    let f_all = build_neg_callee(&env, d_all_params_line, LoopFlavor::AllParams, 5140);
    env.add_fn(
        "AllParamsLine",
        d_all_params_line,
        vec![env.native_str_ty, U32],
        JS_VAL,
        f_all,
        &[],
    );

    add_outer_list(
        &mut env,
        "render_hook_lines",
        d_render_hook,
        "HookLine",
        d_hook_line,
        s_hook_line,
        5160,
    );
    add_outer_list(
        &mut env,
        "render_impure_lines",
        d_render_impure,
        "ImpureLine",
        d_impure_line,
        s_impure_line,
        5170,
    );
    add_outer_list(
        &mut env,
        "render_all_lines",
        d_render_all,
        "AllParamsLine",
        d_all_params_line,
        s_all_line,
        5180,
    );

    {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: d_app,
                instantiation: 0,
            },
            KeyedPhase2Env::mk_sig(vec![U32, env.native_str_ty, U32], JS_VAL),
        );
        let e = FuncBuilder::ENTRY;
        let n = b.param(U32, O);
        let text = b.param(env.native_str_ty, O);
        let sev = b.param(U32, O);
        let _c = env.emit_c0(&mut b, e, 5190);
        let a1 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_render_hook,
                        instantiation: 0,
                    },
                    link_name: s_render_hook,
                },
                args: vec![n, text, sev],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let a2 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_render_impure,
                        instantiation: 0,
                    },
                    link_name: s_render_impure,
                },
                args: vec![n, text, sev],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let a3 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: d_render_all,
                        instantiation: 0,
                    },
                    link_name: s_render_all,
                },
                args: vec![n, text, sev],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(5191),
                    link_name: env.s_arrlit,
                },
                args: vec![a1, a2, a3],
                track_caller: CallerLocation::None,
                semantic: KeyedPhase2Env::mk_marker(env.s_arrlit, 5192),
            },
            JS_VAL,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        env.add_fn(
            "NegApp",
            d_app,
            vec![U32, env.native_str_ty, U32],
            JS_VAL,
            b.finish(),
            &[
                "render_hook_lines",
                "render_impure_lines",
                "render_all_lines",
            ],
        );
    }

    let heap = native_heap_plan();
    let (touched, _counts) = env.run_keyed(&heap);
    for forbidden in ["HookLine", "ImpureLine", "AllParamsLine"] {
        assert!(
            !touched.contains(&JsName::from(forbidden)),
            "{forbidden} must NOT be split into a keyed callee sub-scope"
        );
    }
}

#[test]
fn cleanup_c0_cfg_and_params_respects_shared_borrow_interior_mutability() {
    // Regression test for `Cell<Option<T>>` initialized to `None`, shared-borrowed (`&out`,
    // `mutable: false`) into a closure / host call (`try_host`), then loaded and switched on its
    // discriminant. Interior mutability can mutate the cell through `&out`, so constant-switch
    // folding MUST NOT collapse the `Switch` to the initial `None` branch.
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 99,
                local_hash: 1,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![JS_VAL],
            result: JS_VAL,
            abi: AbiSignature::default(),
        },
    );
    let e = FuncBuilder::ENTRY;
    let bb_none = b.block();
    let bb_some = b.block();
    let raw = b.param(JS_VAL, O);
    let cell = b.cell(JS_VAL, true, O);
    b.effect(e, OpKind::CellAlloc(cell), O);
    let none_opt = b.op(
        e,
        OpKind::Aggregate {
            ty: JS_VAL,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        JS_VAL,
        O,
    );
    let cell_wrap = b.op(
        e,
        OpKind::Aggregate {
            ty: JS_VAL,
            variant: 0,
            active_field: None,
            fields: vec![none_opt],
        },
        JS_VAL,
        O,
    );
    b.effect(e, OpKind::CellStore { cell, v: cell_wrap }, O);
    // Shared borrow `&out` (`mutable: false`), matching `Cell::set(&self, val)` via `try_host`.
    let shared_ref = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Cell(cell),
            path: Vec::new(),
            mutable: false,
        },
        JS_VAL,
        O,
    );
    let _ = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 99,
                        local_hash: 2,
                    },
                    instantiation: 0,
                },
                link_name: StrId(0),
            },
            args: vec![shared_ref, raw],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        UNIT,
        O,
    );
    let loaded = b.op(e, OpKind::CellLoad(cell), JS_VAL, O);
    let inner = b.op(
        e,
        OpKind::Field {
            base: loaded,
            variant: None,
            field: 0,
        },
        JS_VAL,
        O,
    );
    let discr = b.op(e, OpKind::Discriminant(inner), U32, O);
    b.terminate(
        e,
        RTerm::Switch {
            scrut: discr,
            scrut_ty: U32,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget {
                    block: bb_none,
                    args: Vec::new(),
                },
            }],
            default: BlockTarget {
                block: bb_some,
                args: Vec::new(),
            },
        },
    );
    b.terminate(bb_none, RTerm::Unreachable);
    b.terminate(bb_some, RTerm::Return(Some(raw)));

    let mut func = b.finish();
    let changed = super::scopes::cleanup_c0_cfg_and_params(&mut func);
    assert!(
        !changed,
        "shared-borrowed cell must NOT have its post-call discriminant switch constant-folded"
    );
    assert!(
        matches!(func.blocks[FuncBuilder::ENTRY].term, RTerm::Switch { .. }),
        "Switch on cell loaded after shared borrow must remain intact"
    );
}

#[test]
fn scopes_skips_mutated_and_ref_stored_boxnew_and_unboxes_scalar_before_scopes() {
    use crate::opt::memo_slots::is_memo_cache_alloc;

    let mut interns = base_interns();
    let (str_unsized_ty, ref_str, i32_ty, box_u32) =
        (TypeId(9101), TypeId(9102), TypeId(9103), TypeId(9104));
    let s_host_box = interns.intern_str("HostBox");
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    interns.intern_type(TypeDescriptor {
        id: str_unsized_ty,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: JsFacts::plain(str_unsized_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: str_unsized_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, align4),
        js: JsFacts::plain(ref_str),
    });
    interns.intern_type(TypeDescriptor {
        id: i32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: true,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(i32_ty)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: box_u32,
        name: Some(s_host_box),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 9104,
            },
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_host_box,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: JS_VAL,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: JS_VAL,
            }),
            peeled: JS_VAL,
            ..JsFacts::plain(JS_VAL)
        },
    });

    let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
    let use_ref_bytes = interns.intern_bytes(&encode_extern("react", "useRef"));
    let s_c = interns.intern_str("react_c");
    let s_use_ref = interns.intern_str("react_use_ref");
    let s_boxnew = interns.intern_str(HostIntrinsic::BoxNew.section_name());
    let s_boxmut = interns.intern_str(HostIntrinsic::BoxMut.section_name());
    let s_propset = interns.intern_str(HostIntrinsic::PropSet.section_name());
    let s_null = interns.intern_str(HostIntrinsic::Null.section_name());
    let s_current = interns.intern_str("current");

    let comp_id = mk_id(9101);
    let mut b = FuncBuilder::new(
        comp_id,
        Signature {
            abi: AbiSignature::default(),
            arguments: Vec::new(),
            result: JS_VAL,
        },
    );
    let e = FuncBuilder::ENTRY;
    let marker = |b: &mut FuncBuilder, id: u64, section: StrId, args: Vec<ValueId>, ty: TypeId| {
        b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(id),
                    link_name: section,
                },
                args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section,
                    def: synthetic_def(id),
                    helpers: Vec::new(),
                }),
            },
            ty,
            O,
        )
    };
    let ext = |b: &mut FuncBuilder,
               id: u64,
               link_name: StrId,
               bytes: mires_object::jir::BytesId,
               args: Vec<ValueId>| {
        b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mk_id(id),
                    link_name,
                },
                args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(bytes)),
            },
            JS_VAL,
            O,
        )
    };
    let zero_u32 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        O,
    );
    let _c0 = ext(&mut b, 9102, s_c, c_bytes, vec![zero_u32]);
    // 1. Mutable `BoxNew(0_u32)` followed by `BoxMut` -> MUST NOT be memoized.
    let mut_box = marker(&mut b, 9103, s_boxnew, vec![zero_u32], box_u32);
    let _mut_res = marker(&mut b, 9104, s_boxmut, vec![mut_box, mut_box], UNIT);
    // 2. `BoxNew(0_u32)` stored into external `useRef(null).current` via `PropSet` -> MUST NOT be memoized.
    let null_v = marker(&mut b, 9105, s_null, Vec::new(), JS_VAL);
    let ref_obj = ext(&mut b, 9106, s_use_ref, use_ref_bytes, vec![null_v]);
    let ref_box = marker(&mut b, 9107, s_boxnew, vec![zero_u32], box_u32);
    let k_current = b.op(e, OpKind::Const(ConstTree::Str(s_current)), ref_str, O);
    let _set_ref = marker(
        &mut b,
        9108,
        s_propset,
        vec![ref_obj, k_current, ref_box],
        UNIT,
    );
    // 3. Immutable scalar `BoxNew(0_i32)` -> unboxed to `RawToJs(0_i32)` BEFORE `scopes`, so
    //    no dead `c(N)` scope caching a primitive constant is emitted.
    let zero_i32 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        i32_ty,
        O,
    );
    let scalar_box = marker(&mut b, 9109, s_boxnew, vec![zero_i32], JS_VAL);
    b.terminate(e, RTerm::Return(Some(scalar_box)));

    let fn_name = JsName::from("comp_mutable_and_scalar_box");
    let verified = b
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("comp_mutable_and_scalar_box verifies");
    let mut table = BTreeMap::from([(
        fn_name.clone(),
        mk_item("comp_mutable_and_scalar_box", comp_id, &interns, &[]),
    )]);
    let mut funcs = BTreeMap::from([(fn_name.clone(), Ok(verified))]);
    let live = BTreeSet::from([fn_name.clone()]);
    let items = ItemIndex::new();
    let heap = HeapPlan::default();

    let outcome = super::run(&mut table, &mut funcs, &live, &items, &heap);
    assert!(outcome.touched.contains(&fn_name));

    let out_fn = funcs[&fn_name].as_ref().unwrap();
    let out_interns = table[&fn_name].jir.interns().unwrap();
    out_fn
        .verify(&out_interns.types)
        .expect("rewritten function verifies");

    // Zero memo scopes should have been created (empty `c(0)` anchor stripped cleanly!).
    let has_c_alloc = out_fn
        .blocks
        .iter()
        .flat_map(|blk| blk.all_ops())
        .any(|op| is_memo_cache_alloc(op, out_interns).is_some());
    assert!(
        !has_c_alloc,
        "mutated BoxNew, ref-stored BoxNew, and unboxed scalar BoxNew must not create memo scopes"
    );
    // And the eligible `i32` `BoxNew` must have been unboxed to `RawToJs` before scope planning.
    let has_raw_to_js = out_fn
        .blocks
        .iter()
        .flat_map(|blk| blk.all_ops())
        .any(|op| call_host_intrinsic(op, out_interns) == Some(HostIntrinsic::RawToJs));
    assert!(
        has_raw_to_js,
        "eligible i32 BoxNew must be unboxed to RawToJs"
    );
}

struct HostMutTestEnv {
    interns: Interns,
    ref_str: TypeId,
    ref_js: TypeId,
    s_c: StrId,
    s_jsx: StrId,
    s_assign: StrId,
    s_push: StrId,
    s_use_ref: StrId,
    s_use_state: StrId,
    s_objlit: StrId,
    s_arrlit: StrId,
    s_propset: StrId,
    s_propget: StrId,
    s_slotset: StrId,
    s_slotget: StrId,
    s_null: StrId,
    s_div: StrId,
    s_button: StrId,
    s_children: StrId,
    s_class_name: StrId,
    s_card: StrId,
    s_current: StrId,
    s_onclick: StrId,
    s_x: StrId,
    c_bytes: mires_object::jir::BytesId,
    jsx_bytes: mires_object::jir::BytesId,
    assign_bytes: mires_object::jir::BytesId,
    push_bytes: mires_object::jir::BytesId,
    use_ref_bytes: mires_object::jir::BytesId,
    use_state_bytes: mires_object::jir::BytesId,
}

impl HostMutTestEnv {
    fn new() -> Self {
        let mut interns = base_interns();
        let str_ty = TypeId(900);
        let ref_str = TypeId(901);
        let ref_js = TypeId(902);
        interns.intern_type(TypeDescriptor {
            id: str_ty,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
            js: JsFacts::plain(str_ty),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_str,
            name: None,
            kind: TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(ref_str),
        });
        interns.intern_type(TypeDescriptor {
            id: ref_js,
            name: None,
            kind: TypeKind::Reference {
                pointee: JS_VAL,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(ref_js),
        });

        let encode_desc = |desc: Descriptor| -> Vec<u8> {
            let encoded = desc.encode();
            encoded
                .strip_prefix(mires_marker_abi::descriptor::PREFIX)
                .unwrap()
                .as_bytes()
                .to_vec()
        };
        let c_bytes = interns.intern_bytes(&encode_extern("react/compiler-runtime", "c"));
        let jsx_bytes = interns.intern_bytes(&encode_extern("react/jsx-runtime", "jsx"));
        let use_ref_bytes = interns.intern_bytes(&encode_extern("react", "useRef"));
        let use_state_bytes = interns.intern_bytes(&encode_extern("react", "useState"));
        let assign_bytes = interns.intern_bytes(&encode_desc(Descriptor {
            op: JsOp::Call {
                root: BindingRoot::ExplicitGlobal,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "Object.assign".to_owned(),
            slots: BTreeMap::new(),
        }));
        let push_bytes = interns.intern_bytes(&encode_desc(Descriptor {
            op: JsOp::Method {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "push".to_owned(),
            slots: BTreeMap::new(),
        }));

        Self {
            s_c: interns.intern_str("c"),
            s_jsx: interns.intern_str("jsx"),
            s_assign: interns.intern_str("object_assign"),
            s_push: interns.intern_str("arr_push"),
            s_use_ref: interns.intern_str("useRef"),
            s_use_state: interns.intern_str("useState"),
            s_objlit: interns.intern_str(HostIntrinsic::ObjLit.section_name()),
            s_arrlit: interns.intern_str(HostIntrinsic::ArrLit.section_name()),
            s_propset: interns.intern_str(HostIntrinsic::PropSet.section_name()),
            s_propget: interns.intern_str(HostIntrinsic::PropGet.section_name()),
            s_slotset: interns.intern_str(HostIntrinsic::SlotSet.section_name()),
            s_slotget: interns.intern_str(HostIntrinsic::SlotGet.section_name()),
            s_null: interns.intern_str(HostIntrinsic::Null.section_name()),
            s_div: interns.intern_str("div"),
            s_button: interns.intern_str("button"),
            s_children: interns.intern_str("children"),
            s_class_name: interns.intern_str("className"),
            s_card: interns.intern_str("card"),
            s_current: interns.intern_str("current"),
            s_onclick: interns.intern_str("onClick"),
            s_x: interns.intern_str("x"),
            c_bytes,
            jsx_bytes,
            assign_bytes,
            push_bytes,
            use_ref_bytes,
            use_state_bytes,
            interns,
            ref_str,
            ref_js,
        }
    }

    fn sig(args: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            abi: AbiSignature {
                parameters: args.len() as u16,
                ..AbiSignature::default()
            },
            arguments: args,
            result,
        }
    }

    fn item_id(hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: hash,
            },
            instantiation: 0,
        }
    }

    fn marker(
        b: &mut FuncBuilder,
        hash: u64,
        sec: StrId,
        args: Vec<ValueId>,
        res_ty: TypeId,
    ) -> ValueId {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: Self::item_id(hash),
                    link_name: sec,
                },
                args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: sec,
                    def: synthetic_def(hash),
                    helpers: Vec::new(),
                }),
            },
            res_ty,
            O,
        )
    }

    fn ext(
        b: &mut FuncBuilder,
        hash: u64,
        link_name: StrId,
        bytes: mires_object::jir::BytesId,
        args: Vec<ValueId>,
    ) -> ValueId {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: Self::item_id(hash),
                    link_name,
                },
                args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(bytes)),
            },
            JS_VAL,
            O,
        )
    }

    fn emit_c0(&self, b: &mut FuncBuilder, hash: u64) -> ValueId {
        let z0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        Self::ext(b, hash, self.s_c, self.c_bytes, vec![z0])
    }

    fn const_str(&self, b: &mut FuncBuilder, sid: StrId) -> ValueId {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Str(sid)),
            self.ref_str,
            O,
        )
    }

    fn cache_size_in(func: &Func, interns: &Interns) -> Option<usize> {
        let du = build_defs_and_uses(func);
        for blk in &func.blocks {
            for op in blk.all_ops() {
                if let Some(sz_arg) = is_memo_cache_alloc(op, interns) {
                    return const_u32_val(func, &interns.types, &du.defs, sz_arg);
                }
            }
        }
        None
    }
}

#[test]
fn host_object_spread_propset_and_array_mutations_never_cache_zero_deps() {
    let env = HostMutTestEnv::new();
    let e = FuncBuilder::ENTRY;

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut live: BTreeSet<JsName> = BTreeSet::new();
    let mut add_fn = |name: &str, hash: u64, func: Func| {
        let jn = JsName::new(name.to_owned());
        table.insert(
            jn.clone(),
            mk_item(name, HostMutTestEnv::item_id(hash), &env.interns, &[]),
        );
        let verified = func
            .into_verified::<PreAbi>(&env.interns.types)
            .unwrap_or_else(|err| panic!("{name} verifies: {err:?}"));
        funcs.insert(jn.clone(), Ok(verified));
        live.insert(jn);
    };

    // 1. `obj0()` + `Object.assign(props, spread)` + `jsx("div", props)`
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(101),
            HostMutTestEnv::sig(vec![JS_VAL], JS_VAL),
        );
        let spread = b.param(JS_VAL, O);
        let _c0 = env.emit_c0(&mut b, 1001);
        let props = HostMutTestEnv::marker(&mut b, 1002, env.s_objlit, vec![], JS_VAL);
        let _assigned = HostMutTestEnv::ext(
            &mut b,
            1003,
            env.s_assign,
            env.assign_bytes,
            vec![props, spread],
        );
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 1004, env.s_jsx, env.jsx_bytes, vec![div, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn("comp_obj_assign_spread", 101, b.finish());
    }

    // 2. `obj("className", "card")` + `PropSet(props, "children", reactive)` + `jsx("div", props)`
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(102),
            HostMutTestEnv::sig(vec![JS_VAL], JS_VAL),
        );
        let reactive = b.param(JS_VAL, O);
        let _c0 = env.emit_c0(&mut b, 1011);
        let k_cls = env.const_str(&mut b, env.s_class_name);
        let v_card = env.const_str(&mut b, env.s_card);
        let props = HostMutTestEnv::marker(&mut b, 1012, env.s_objlit, vec![k_cls, v_card], JS_VAL);
        let k_children = env.const_str(&mut b, env.s_children);
        let _set = HostMutTestEnv::marker(
            &mut b,
            1013,
            env.s_propset,
            vec![props, k_children, reactive],
            UNIT,
        );
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 1014, env.s_jsx, env.jsx_bytes, vec![div, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn("comp_obj_propset_overflow", 102, b.finish());
    }

    // 3. `arr0()` + `SlotSet(arr, 0, reactive)` + `jsx("div", obj1("children", arr))`
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(103),
            HostMutTestEnv::sig(vec![JS_VAL], JS_VAL),
        );
        let reactive = b.param(JS_VAL, O);
        let _c0 = env.emit_c0(&mut b, 1021);
        let arr = HostMutTestEnv::marker(&mut b, 1022, env.s_arrlit, vec![], JS_VAL);
        let idx0 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let _set =
            HostMutTestEnv::marker(&mut b, 1023, env.s_slotset, vec![arr, idx0, reactive], UNIT);
        let k_children = env.const_str(&mut b, env.s_children);
        let props =
            HostMutTestEnv::marker(&mut b, 1024, env.s_objlit, vec![k_children, arr], JS_VAL);
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 1025, env.s_jsx, env.jsx_bytes, vec![div, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn("comp_arr_slotset", 103, b.finish());
    }

    // 4. `arr0()` + `arr.push(reactive)` + `jsx("div", obj1("children", arr))`
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(104),
            HostMutTestEnv::sig(vec![JS_VAL], JS_VAL),
        );
        let reactive = b.param(JS_VAL, O);
        let _c0 = env.emit_c0(&mut b, 1031);
        let arr = HostMutTestEnv::marker(&mut b, 1032, env.s_arrlit, vec![], JS_VAL);
        let _pushed = HostMutTestEnv::ext(
            &mut b,
            1033,
            env.s_push,
            env.push_bytes,
            vec![arr, reactive],
        );
        let k_children = env.const_str(&mut b, env.s_children);
        let props =
            HostMutTestEnv::marker(&mut b, 1034, env.s_objlit, vec![k_children, arr], JS_VAL);
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 1035, env.s_jsx, env.jsx_bytes, vec![div, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn("comp_arr_push_extern", 104, b.finish());
    }

    // 5a. Cell-backed `obj0()` + immutable `BorrowView(Cell)` + `Deref` + `Object.assign`
    // 5b. Cell-backed `obj0()` + immutable `BorrowView(Cell)` + `Deref` + `PropSet`
    for (idx, (name, hash, use_assign)) in [
        ("comp_cell_borrow_assign", 105u64, true),
        ("comp_cell_borrow_propset", 106u64, false),
    ]
    .into_iter()
    .enumerate()
    {
        let base = 1040 + (idx as u64) * 10;
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(hash),
            HostMutTestEnv::sig(vec![JS_VAL], JS_VAL),
        );
        let reactive = b.param(JS_VAL, O);
        let _c0 = env.emit_c0(&mut b, base + 1);
        let cell = b.cell(JS_VAL, false, O);
        b.effect(e, OpKind::CellAlloc(cell), O);
        let init_obj = HostMutTestEnv::marker(&mut b, base + 2, env.s_objlit, vec![], JS_VAL);
        b.effect(e, OpKind::CellStore { cell, v: init_obj }, O);
        let bv = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            env.ref_js,
            O,
        );
        let target = b.op(e, OpKind::Deref(bv), JS_VAL, O);
        if use_assign {
            let _assigned = HostMutTestEnv::ext(
                &mut b,
                base + 3,
                env.s_assign,
                env.assign_bytes,
                vec![target, reactive],
            );
        } else {
            let k_children = env.const_str(&mut b, env.s_children);
            let _set = HostMutTestEnv::marker(
                &mut b,
                base + 3,
                env.s_propset,
                vec![target, k_children, reactive],
                UNIT,
            );
        }
        let loaded = b.op(e, OpKind::CellLoad(cell), JS_VAL, O);
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(
            &mut b,
            base + 4,
            env.s_jsx,
            env.jsx_bytes,
            vec![div, loaded],
        );
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn(name, hash, b.finish());
    }

    let items = ItemIndex::new();
    let heap = HeapPlan::default();
    let facts = analysis::analyze_program(&table, &funcs, &live, &items);
    for name in [
        "comp_obj_assign_spread",
        "comp_obj_propset_overflow",
        "comp_arr_slotset",
        "comp_arr_push_extern",
        "comp_cell_borrow_assign",
        "comp_cell_borrow_propset",
    ] {
        let jn = JsName::from(name);
        let func = funcs[&jn].as_ref().unwrap();
        let an = analysis::FunctionReactAnalysis::analyze(func, &env.interns, &items, &facts);
        let ret_val = match func.blocks[e].term {
            RTerm::Return(Some(v)) => v,
            _ => panic!("{name} must return a value"),
        };
        assert!(
            !an.stable_values[ret_val],
            "{name}: mutated host object/array must NEVER mark JSX result stable"
        );
    }

    let _outcome = super::run(&mut table, &mut funcs, &live, &items, &heap);
    for name in [
        "comp_obj_assign_spread",
        "comp_obj_propset_overflow",
        "comp_arr_slotset",
        "comp_arr_push_extern",
        "comp_cell_borrow_assign",
        "comp_cell_borrow_propset",
    ] {
        let jn = JsName::from(name);
        let out_fn = funcs[&jn].as_ref().unwrap();
        let out_ins = table[&jn].jir.interns().unwrap();
        out_fn
            .verify(&out_ins.types)
            .unwrap_or_else(|err| panic!("{name} verifies after pass: {err:?}"));
        assert_eq!(
            HostMutTestEnv::cache_size_in(out_fn, out_ins),
            None,
            "{name}: mutated host object/array must fail closed and never emit a 0-dep cache"
        );
    }
}

#[test]
fn uninlined_host_mutators_fail_closed_and_local_obj_stays_pure() {
    let mut env = HostMutTestEnv::new();
    let s_helper_assign = env.interns.intern_str("helper_props_assign");
    let s_helper_propset = env.interns.intern_str("helper_prop_set");
    let e = FuncBuilder::ENTRY;

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut live: BTreeSet<JsName> = BTreeSet::new();
    let mut add_fn = |name: &str, hash: u64, func: Func, deps: &[&str]| {
        let jn = JsName::new(name.to_owned());
        table.insert(
            jn.clone(),
            mk_item(name, HostMutTestEnv::item_id(hash), &env.interns, deps),
        );
        let verified = func
            .into_verified::<PreAbi>(&env.interns.types)
            .unwrap_or_else(|err| panic!("{name} verifies: {err:?}"));
        funcs.insert(jn.clone(), Ok(verified));
        live.insert(jn);
    };

    // Uninlined `helper_props_assign(target: &JsValue, src: JsValue)` -> NOT render_pure / host_args_readonly
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(201),
            HostMutTestEnv::sig(vec![env.ref_js, JS_VAL], UNIT),
        );
        let target_ref = b.param(env.ref_js, O);
        let src = b.param(JS_VAL, O);
        let target = b.op(e, OpKind::Deref(target_ref), JS_VAL, O);
        let _assigned = HostMutTestEnv::ext(
            &mut b,
            2001,
            env.s_assign,
            env.assign_bytes,
            vec![target, src],
        );
        b.terminate(e, RTerm::Return(None));
        add_fn("helper_props_assign", 201, b.finish(), &[]);
    }

    // Uninlined `helper_prop_set(target: &JsValue, k: &str, v: JsValue)` -> NOT render_pure / host_args_readonly
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(202),
            HostMutTestEnv::sig(vec![env.ref_js, env.ref_str, JS_VAL], UNIT),
        );
        let target_ref = b.param(env.ref_js, O);
        let key = b.param(env.ref_str, O);
        let val = b.param(JS_VAL, O);
        let target = b.op(e, OpKind::Deref(target_ref), JS_VAL, O);
        let _set =
            HostMutTestEnv::marker(&mut b, 2002, env.s_propset, vec![target, key, val], UNIT);
        b.terminate(e, RTerm::Return(None));
        add_fn("helper_prop_set", 202, b.finish(), &[]);
    }

    // Strictly local object builder `helper_local_props(x: JsValue) -> JsValue` -> STILL render_pure!
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(203),
            HostMutTestEnv::sig(vec![JS_VAL], JS_VAL),
        );
        let x = b.param(JS_VAL, O);
        let local_obj = HostMutTestEnv::marker(&mut b, 2003, env.s_objlit, vec![], JS_VAL);
        let k_x = env.const_str(&mut b, env.s_x);
        let _set =
            HostMutTestEnv::marker(&mut b, 2004, env.s_propset, vec![local_obj, k_x, x], UNIT);
        b.terminate(e, RTerm::Return(Some(local_obj)));
        add_fn("helper_local_props", 203, b.finish(), &[]);
    }

    // Component calling uninlined `helper_props_assign(&cell, spread)` and `helper_prop_set(&cell, "children", x)`
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(204),
            HostMutTestEnv::sig(vec![JS_VAL], JS_VAL),
        );
        let spread = b.param(JS_VAL, O);
        let _c0 = env.emit_c0(&mut b, 2011);
        let cell = b.cell(JS_VAL, false, O);
        b.effect(e, OpKind::CellAlloc(cell), O);
        let init_obj = HostMutTestEnv::marker(&mut b, 2012, env.s_objlit, vec![], JS_VAL);
        b.effect(e, OpKind::CellStore { cell, v: init_obj }, O);
        let bv1 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            env.ref_js,
            O,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(201),
                    link_name: s_helper_assign,
                },
                args: vec![bv1, spread],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        let bv2 = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            env.ref_js,
            O,
        );
        let k_children = env.const_str(&mut b, env.s_children);
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(202),
                    link_name: s_helper_propset,
                },
                args: vec![bv2, k_children, spread],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        let loaded = b.op(e, OpKind::CellLoad(cell), JS_VAL, O);
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 2013, env.s_jsx, env.jsx_bytes, vec![div, loaded]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn(
            "comp_calls_uninlined_mutators",
            204,
            b.finish(),
            &["helper_props_assign", "helper_prop_set"],
        );
    }

    let items = ItemIndex::new();
    let heap = HeapPlan::default();
    let facts = analysis::analyze_program(&table, &funcs, &live, &items);

    for helper in ["helper_props_assign", "helper_prop_set"] {
        let jn = JsName::from(helper);
        assert!(
            !facts.render_pure.contains(&jn),
            "{helper} mutates a parameter host object and must NOT be render_pure"
        );
        assert!(
            !facts.arg_mut_pure.contains(&jn),
            "{helper} mutates a parameter host object and must NOT be arg_mut_pure"
        );
        assert!(
            !facts.host_args_readonly.contains(&jn),
            "{helper} mutates a parameter host object and must NOT be host_args_readonly"
        );
    }
    assert!(
        facts
            .render_pure
            .contains(&JsName::from("helper_local_props")),
        "helper_local_props mutates only its fresh local ObjLit and must remain render_pure"
    );
    assert!(
        facts
            .host_args_readonly
            .contains(&JsName::from("helper_local_props")),
        "helper_local_props must remain host_args_readonly"
    );

    let _outcome = super::run(&mut table, &mut funcs, &live, &items, &heap);
    let jn = JsName::from("comp_calls_uninlined_mutators");
    let out_fn = funcs[&jn].as_ref().unwrap();
    let out_ins = table[&jn].jir.interns().unwrap();
    out_fn
        .verify(&out_ins.types)
        .expect("comp_calls_uninlined_mutators verifies after pass");
    assert_eq!(
        HostMutTestEnv::cache_size_in(out_fn, out_ins),
        None,
        "calling uninlined host mutators on a cell-backed ObjLit must fail closed"
    );
}

#[test]
fn use_ref_prop_get_and_immutable_host_memo_regressions() {
    let env = HostMutTestEnv::new();
    let e = FuncBuilder::ENTRY;

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut live: BTreeSet<JsName> = BTreeSet::new();
    let mut add_fn = |name: &str, hash: u64, func: Func| {
        let jn = JsName::new(name.to_owned());
        table.insert(
            jn.clone(),
            mk_item(name, HostMutTestEnv::item_id(hash), &env.interns, &[]),
        );
        let verified = func
            .into_verified::<PreAbi>(&env.interns.types)
            .unwrap_or_else(|err| panic!("{name} verifies: {err:?}"));
        funcs.insert(jn.clone(), Ok(verified));
        live.insert(jn);
    };

    // Component reading `useRef(null).current`: MUST NOT collapse `PropGet(r, "current")` into 0 deps!
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(205),
            HostMutTestEnv::sig(vec![], JS_VAL),
        );
        let _c0 = env.emit_c0(&mut b, 2021);
        let null_v = HostMutTestEnv::marker(&mut b, 2022, env.s_null, vec![], JS_VAL);
        let r = HostMutTestEnv::ext(&mut b, 2023, env.s_use_ref, env.use_ref_bytes, vec![null_v]);
        let k_cur = env.const_str(&mut b, env.s_current);
        let cur = HostMutTestEnv::marker(&mut b, 2024, env.s_propget, vec![r, k_cur], JS_VAL);
        let k_children = env.const_str(&mut b, env.s_children);
        let props =
            HostMutTestEnv::marker(&mut b, 2025, env.s_objlit, vec![k_children, cur], JS_VAL);
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 2026, env.s_jsx, env.jsx_bytes, vec![div, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn("comp_use_ref_prop_get", 205, b.finish());
    }

    // Component mutating `useRef(null).current` synchronously before reading it: MUST NOT sink PropGet!
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(206),
            HostMutTestEnv::sig(vec![JS_VAL], JS_VAL),
        );
        let reactive = b.param(JS_VAL, O);
        let _c0 = env.emit_c0(&mut b, 2031);
        let null_v = HostMutTestEnv::marker(&mut b, 2032, env.s_null, vec![], JS_VAL);
        let r = HostMutTestEnv::ext(&mut b, 2033, env.s_use_ref, env.use_ref_bytes, vec![null_v]);
        let k_cur = env.const_str(&mut b, env.s_current);
        let _set =
            HostMutTestEnv::marker(&mut b, 2034, env.s_propset, vec![r, k_cur, reactive], UNIT);
        let cur = HostMutTestEnv::marker(&mut b, 2035, env.s_propget, vec![r, k_cur], JS_VAL);
        let k_children = env.const_str(&mut b, env.s_children);
        let props =
            HostMutTestEnv::marker(&mut b, 2036, env.s_objlit, vec![k_children, cur], JS_VAL);
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 2037, env.s_jsx, env.jsx_bytes, vec![div, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn("comp_use_ref_mutated_before_read", 206, b.finish());
    }

    // Positive regression 1: static immutable `ObjLit` + `jsx` STILL caches with 0 deps (`c(1)`)!
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(207),
            HostMutTestEnv::sig(vec![], JS_VAL),
        );
        let _c0 = env.emit_c0(&mut b, 2041);
        let k_cls = env.const_str(&mut b, env.s_class_name);
        let v_card = env.const_str(&mut b, env.s_card);
        let props = HostMutTestEnv::marker(&mut b, 2042, env.s_objlit, vec![k_cls, v_card], JS_VAL);
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 2043, env.s_jsx, env.jsx_bytes, vec![div, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn("comp_immutable_static_jsx", 207, b.finish());
    }

    // Positive regression 2: reactive immutable `ObjLit` + `jsx` STILL caches with 1 dep (`c(2)`)!
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(208),
            HostMutTestEnv::sig(vec![JS_VAL], JS_VAL),
        );
        let reactive = b.param(JS_VAL, O);
        let _c0 = env.emit_c0(&mut b, 2051);
        let k_children = env.const_str(&mut b, env.s_children);
        let props = HostMutTestEnv::marker(
            &mut b,
            2052,
            env.s_objlit,
            vec![k_children, reactive],
            JS_VAL,
        );
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 2053, env.s_jsx, env.jsx_bytes, vec![div, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn("comp_immutable_reactive_jsx", 208, b.finish());
    }

    // Positive regression 3: mutating `useState` slot 0 MUST NOT taint stable setter in slot 1!
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(209),
            HostMutTestEnv::sig(vec![JS_VAL], JS_VAL),
        );
        let reactive = b.param(JS_VAL, O);
        let _c0 = env.emit_c0(&mut b, 2061);
        let init_v = HostMutTestEnv::marker(&mut b, 2062, env.s_null, vec![], JS_VAL);
        let pair = HostMutTestEnv::ext(
            &mut b,
            2063,
            env.s_use_state,
            env.use_state_bytes,
            vec![init_v],
        );
        let idx0 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let idx1 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let st = HostMutTestEnv::marker(&mut b, 2064, env.s_slotget, vec![pair, idx0], JS_VAL);
        let setter = HostMutTestEnv::marker(&mut b, 2065, env.s_slotget, vec![pair, idx1], JS_VAL);
        let k_x = env.const_str(&mut b, env.s_x);
        let _mut_st =
            HostMutTestEnv::marker(&mut b, 2066, env.s_propset, vec![st, k_x, reactive], UNIT);
        let k_onclick = env.const_str(&mut b, env.s_onclick);
        let props =
            HostMutTestEnv::marker(&mut b, 2067, env.s_objlit, vec![k_onclick, setter], JS_VAL);
        let btn = env.const_str(&mut b, env.s_button);
        let el = HostMutTestEnv::ext(&mut b, 2068, env.s_jsx, env.jsx_bytes, vec![btn, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn("comp_use_state_setter_preserved", 209, b.finish());
    }

    let items = ItemIndex::new();
    let heap = HeapPlan::default();
    let _outcome = super::run(&mut table, &mut funcs, &live, &items, &heap);

    let verify_and_slots = |name: &str| -> Option<usize> {
        let jn = JsName::from(name);
        let out_fn = funcs[&jn].as_ref().unwrap();
        let out_ins = table[&jn].jir.interns().unwrap();
        out_fn
            .verify(&out_ins.types)
            .unwrap_or_else(|err| panic!("{name} verifies after pass: {err:?}"));
        HostMutTestEnv::cache_size_in(out_fn, out_ins)
    };

    assert_eq!(
        verify_and_slots("comp_use_ref_prop_get"),
        Some(2),
        "PropGet(useRef, \"current\") must remain a reactive dep (c(2)), never 0-dep cached (c(1))"
    );
    assert_ne!(
        verify_and_slots("comp_use_ref_mutated_before_read"),
        Some(1),
        "mutated useRef read must NEVER collapse to a 0-dep cache"
    );
    assert_eq!(
        verify_and_slots("comp_immutable_static_jsx"),
        Some(1),
        "immutable static JSX must still memoize with 0 deps (c(1))"
    );
    assert_eq!(
        verify_and_slots("comp_immutable_reactive_jsx"),
        Some(2),
        "immutable reactive JSX must still memoize with 1 dep (c(2))"
    );
    assert_eq!(
        verify_and_slots("comp_use_state_setter_preserved"),
        Some(1),
        "mutating useState slot 0 must not contaminate stable setter in slot 1 (c(1))"
    );
}

#[test]
fn host_param_mutator_and_fresh_return_summary_stay_sound() {
    let mut env = HostMutTestEnv::new();
    let e = FuncBuilder::ENTRY;
    let s_helper_set_children = env.interns.intern_str("helper_set_children");
    let s_helper_wide_row = env.interns.intern_str("helper_wide_row");
    let s_helper_leaking_row = env.interns.intern_str("helper_leaking_row");
    let s_key = env.interns.intern_str("key");
    let s_leak_fn = env.interns.intern_str("leak_extern");
    let leak_bytes = env.interns.intern_bytes(&encode_extern("ext-leak", "leak"));

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut live: BTreeSet<JsName> = BTreeSet::new();
    let mut add_fn = |name: &str, hash: u64, func: Func, refs: &[&str]| {
        let jn = JsName::new(name.to_owned());
        table.insert(
            jn.clone(),
            mk_item(name, HostMutTestEnv::item_id(hash), &env.interns, refs),
        );
        let verified = func
            .into_verified::<PreAbi>(&env.interns.types)
            .unwrap_or_else(|err| panic!("{name} verifies: {err:?}"));
        funcs.insert(jn.clone(), Ok(verified));
        live.insert(jn);
    };

    // 1. `helper_set_children(props: &JsValue, child: JsValue)`: mutates `*param[0]` via PropSet.
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(210),
            HostMutTestEnv::sig(vec![env.ref_js, JS_VAL], UNIT),
        );
        let p_ref = b.param(env.ref_js, O);
        let child = b.param(JS_VAL, O);
        let props = b.op(e, OpKind::Deref(p_ref), JS_VAL, O);
        let k_children = env.const_str(&mut b, env.s_children);
        let _set = HostMutTestEnv::marker(
            &mut b,
            2101,
            env.s_propset,
            vec![props, k_children, child],
            UNIT,
        );
        b.terminate(e, RTerm::Return(None));
        add_fn("helper_set_children", 210, b.finish(), &[]);
    }

    // 2. `helper_wide_row(child: JsValue) -> Element`: stores fresh ObjLit in cell, passes `&cell`
    //    to `helper_set_children`, then returns a fresh JSX element (like `WideRow`).
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(211),
            HostMutTestEnv::sig(vec![JS_VAL], JS_VAL),
        );
        let child = b.param(JS_VAL, O);
        let props = HostMutTestEnv::marker(&mut b, 2111, env.s_objlit, vec![], JS_VAL);
        let cell = b.cell(JS_VAL, false, O);
        b.effect(e, OpKind::CellAlloc(cell), O);
        b.effect(e, OpKind::CellStore { cell, v: props }, O);
        let bv = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            env.ref_js,
            O,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(210),
                    link_name: s_helper_set_children,
                },
                args: vec![bv, child],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        let loaded = b.op(e, OpKind::CellLoad(cell), JS_VAL, O);
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 2112, env.s_jsx, env.jsx_bytes, vec![div, loaded]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn("helper_wide_row", 211, b.finish(), &["helper_set_children"]);
    }

    // 3. `helper_keyed_row(child: JsValue, key: JsValue) -> Element`: calls `helper_wide_row` and
    //    sets `.key` on the freshly returned element (like keyed list loops).
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(212),
            HostMutTestEnv::sig(vec![JS_VAL, JS_VAL], JS_VAL),
        );
        let child = b.param(JS_VAL, O);
        let key = b.param(JS_VAL, O);
        let el = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(211),
                    link_name: s_helper_wide_row,
                },
                args: vec![child],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let k_key = env.const_str(&mut b, s_key);
        let _set = HostMutTestEnv::marker(&mut b, 2121, env.s_propset, vec![el, k_key, key], UNIT);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn("helper_keyed_row", 212, b.finish(), &["helper_wide_row"]);
    }

    // 4. Negative: `helper_leaking_row() -> JsValue` leaks its fresh `ObjLit` to an unknown extern
    //    before returning it, so `helper_mutates_leaked` MUST NOT become render_pure.
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(213),
            HostMutTestEnv::sig(vec![], JS_VAL),
        );
        let obj = HostMutTestEnv::marker(&mut b, 2131, env.s_objlit, vec![], JS_VAL);
        let _leaked = HostMutTestEnv::ext(&mut b, 2132, s_leak_fn, leak_bytes, vec![obj]);
        b.terminate(e, RTerm::Return(Some(obj)));
        add_fn("helper_leaking_row", 213, b.finish(), &[]);
    }
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(214),
            HostMutTestEnv::sig(vec![JS_VAL], JS_VAL),
        );
        let key = b.param(JS_VAL, O);
        let el = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(213),
                    link_name: s_helper_leaking_row,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            JS_VAL,
            O,
        );
        let k_key = env.const_str(&mut b, s_key);
        let _set = HostMutTestEnv::marker(&mut b, 2141, env.s_propset, vec![el, k_key, key], UNIT);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn(
            "helper_mutates_leaked",
            214,
            b.finish(),
            &["helper_leaking_row"],
        );
    }

    let items = ItemIndex::new();
    let facts = analysis::analyze_program(&table, &funcs, &live, &items);

    assert!(
        !facts
            .render_pure
            .contains(&JsName::from("helper_set_children")),
        "helper_set_children mutates *param[0] and must stay excluded from render_pure"
    );
    assert!(
        !facts
            .host_args_readonly
            .contains(&JsName::from("helper_set_children")),
        "helper_set_children must stay excluded from host_args_readonly so call sites record mutations"
    );
    assert!(
        facts.render_pure.contains(&JsName::from("helper_wide_row")),
        "helper_wide_row only passes a frame-local borrow to helper_set_children and must be render_pure"
    );
    assert!(
        facts
            .host_args_readonly
            .contains(&JsName::from("helper_wide_row")),
        "helper_wide_row must be host_args_readonly"
    );
    assert!(
        facts.render_pure.contains(&JsName::from("helper_keyed_row")),
        "helper_keyed_row mutates .key only on helper_wide_row's fresh return and must be render_pure"
    );
    assert!(
        !facts
            .render_pure
            .contains(&JsName::from("helper_mutates_leaked")),
        "leaked return object must NOT qualify as returns_fresh_host_obj"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end PreAbi fixture covering inline use_ref BoxRef, Ref prop child, State::with positive control, and callback-only useRef stability"
)]
fn mutable_ref_boxref_not_cached_while_state_with_and_callback_only_ref_preserve_memo() {
    let mut env = HostMutTestEnv::new();
    let e = FuncBuilder::ENTRY;

    // Distinct nominal wrapper ADTs wrapping `JS_VAL` (`HostHandle(u32)` -> 2-layer wrappers,
    // matching real `Ref<T>` and `State<T>`):
    // - `REF_HANDLE`: `struct Ref(HostHandle)` returned by `use_ref` and mutated via `BoxMut`
    // - `STATE_HANDLE`: `struct State(HostHandle)` returned by `use_state`, NEVER mutated via `BoxMut`
    // - `PAIR`: `struct Pair { a: u32, b: u32 }` (exercises both whole `BoxRef` and `BoxRefFields`)
    const PAIR: TypeId = TypeId(930);
    const REF_PAIR_VAL: TypeId = TypeId(931);
    const MUT_REF_PAIR_VAL: TypeId = TypeId(932);
    const REF_HANDLE: TypeId = TypeId(933);
    const STATE_HANDLE: TypeId = TypeId(934);
    const READ_A_CLOS: TypeId = TypeId(935);
    const MUT_CLOS: TypeId = TypeId(936);
    const EFFECT_CLOS: TypeId = TypeId(937);
    const CB_REF_CLOS: TypeId = TypeId(938);

    let d_pair = DefinitionId {
        crate_id: 9,
        local_hash: 1,
    };
    let d_ref_handle = DefinitionId {
        crate_id: 9,
        local_hash: 2,
    };
    let d_state_handle = DefinitionId {
        crate_id: 9,
        local_hash: 3,
    };
    let d_read_a = DefinitionId {
        crate_id: 9,
        local_hash: 4,
    };
    let d_mut_pair = DefinitionId {
        crate_id: 9,
        local_hash: 5,
    };
    let d_effect_cb = DefinitionId {
        crate_id: 9,
        local_hash: 6,
    };
    let d_click_cb = DefinitionId {
        crate_id: 9,
        local_hash: 7,
    };

    let intern_wrapper = |interns: &mut Interns, id: TypeId, def: DefinitionId| {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def,
                args: vec![PAIR],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: JS_VAL,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: JS_VAL,
                }),
                peeled: U32,
                ..JsFacts::plain(U32)
            },
        });
    };
    let mk_entry = |name: &str, args: Vec<TypeId>, res: TypeId| ItemEntry {
        name: name.to_owned(),
        params: Some(args.len()),
        result: Some(res),
        arguments: args,
        caller_location: false,
        caller_location_def: None,
        is_core: false,
        is_zst_closure_receiver: false,
        standard: None,
    };

    env.interns.intern_type(TypeDescriptor {
        id: PAIR,
        name: None,
        kind: TypeKind::Adt {
            def: d_pair,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: U32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(PAIR),
    });
    env.interns.intern_type(TypeDescriptor {
        id: REF_PAIR_VAL,
        name: None,
        kind: TypeKind::Reference {
            pointee: PAIR,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(REF_PAIR_VAL),
    });
    env.interns.intern_type(TypeDescriptor {
        id: MUT_REF_PAIR_VAL,
        name: None,
        kind: TypeKind::Reference {
            pointee: PAIR,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(MUT_REF_PAIR_VAL),
    });
    intern_wrapper(&mut env.interns, REF_HANDLE, d_ref_handle);
    intern_wrapper(&mut env.interns, STATE_HANDLE, d_state_handle);
    env.interns.intern_type(TypeDescriptor {
        id: READ_A_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: d_read_a,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(READ_A_CLOS),
    });
    env.interns.intern_type(TypeDescriptor {
        id: MUT_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: d_mut_pair,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(MUT_CLOS),
    });
    env.interns.intern_type(TypeDescriptor {
        id: EFFECT_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: d_effect_cb,
            upvars: vec![REF_HANDLE],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(EFFECT_CLOS),
    });
    env.interns.intern_type(TypeDescriptor {
        id: CB_REF_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: d_click_cb,
            upvars: vec![JS_VAL],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(CB_REF_CLOS),
    });

    let s_boxnew = env.interns.intern_str(HostIntrinsic::BoxNew.section_name());
    let s_boxref = env.interns.intern_str(HostIntrinsic::BoxRef.section_name());
    let s_boxmut = env.interns.intern_str(HostIntrinsic::BoxMut.section_name());
    let s_erase = env.interns.intern_str(HostIntrinsic::Erase.section_name());
    let s_is_null = env.interns.intern_str(HostIntrinsic::IsNull.section_name());
    let s_cb0 = env
        .interns
        .intern_str(HostIntrinsic::Callback0.section_name());
    let s_cb1 = env
        .interns
        .intern_str(HostIntrinsic::Callback1.section_name());
    let s_use_effect = env.interns.intern_str("useEffect");
    let use_effect_bytes = env
        .interns
        .intern_bytes(&encode_extern("react", "useEffect"));
    let s_use_ref_pair = env.interns.intern_str("use_ref_pair");

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut live: BTreeSet<JsName> = BTreeSet::new();
    let mut items = ItemIndex::new();
    let mut add_fn = |name: &str, item_id: ItemId, func: Func, deps: &[&str]| {
        let jn = JsName::new(name.to_owned());
        table.insert(jn.clone(), mk_item(name, item_id, &env.interns, deps));
        let verified = func
            .into_verified::<PreAbi>(&env.interns.types)
            .unwrap_or_else(|err| panic!("{name} verifies: {err:?}"));
        funcs.insert(jn.clone(), Ok(verified));
        live.insert(jn);
    };

    // Closure 1: `read_a_clos(env, p: &Pair) -> u32` (nontrivial: adds +1, reads only `p.a`).
    {
        let item_id = ItemId {
            definition: d_read_a,
            instantiation: READ_A_CLOS.0,
        };
        let mut b = FuncBuilder::new(
            item_id,
            HostMutTestEnv::sig(vec![READ_A_CLOS, REF_PAIR_VAL], U32),
        );
        let _env_p = b.param(READ_A_CLOS, O);
        let p = b.param(REF_PAIR_VAL, O);
        let deref_p = b.op(e, OpKind::Deref(p), PAIR, O);
        let a = b.op(
            e,
            OpKind::Field {
                base: deref_p,
                variant: None,
                field: 0,
            },
            U32,
            O,
        );
        let mut acc = a;
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        for _ in 0..8 {
            acc = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc,
                    r: one,
                    ty: U32,
                },
                U32,
                O,
            );
        }
        b.terminate(e, RTerm::Return(Some(acc)));
        add_fn("read_a_clos", item_id, b.finish(), &[]);
        items.insert(
            item_id,
            mk_entry("read_a_clos", vec![READ_A_CLOS, REF_PAIR_VAL], U32),
        );
    }

    // Closure 2: `mut_pair_clos(env, p: &mut Pair) -> ()`.
    {
        let item_id = ItemId {
            definition: d_mut_pair,
            instantiation: MUT_CLOS.0,
        };
        let mut b = FuncBuilder::new(
            item_id,
            HostMutTestEnv::sig(vec![MUT_CLOS, MUT_REF_PAIR_VAL], UNIT),
        );
        let _env_p = b.param(MUT_CLOS, O);
        let _p = b.param(MUT_REF_PAIR_VAL, O);
        let u = b.op(e, OpKind::Const(ConstTree::Unit), UNIT, O);
        b.terminate(e, RTerm::Return(Some(u)));
        add_fn("mut_pair_clos", item_id, b.finish(), &[]);
        items.insert(
            item_id,
            mk_entry("mut_pair_clos", vec![MUT_CLOS, MUT_REF_PAIR_VAL], UNIT),
        );
    }

    // Closure 3: `effect_mut_ref(env: (Ref<Pair>,)) -> ()` calling `BoxMut(env.0, mut_pair_clos)`.
    {
        let item_id = ItemId {
            definition: d_effect_cb,
            instantiation: EFFECT_CLOS.0,
        };
        let mut b = FuncBuilder::new(item_id, HostMutTestEnv::sig(vec![EFFECT_CLOS], UNIT));
        let env_p = b.param(EFFECT_CLOS, O);
        let r = b.op(
            e,
            OpKind::Field {
                base: env_p,
                variant: None,
                field: 0,
            },
            REF_HANDLE,
            O,
        );
        let raw_r = b.op(
            e,
            OpKind::Field {
                base: r,
                variant: None,
                field: 0,
            },
            JS_VAL,
            O,
        );
        let mclos = b.op(
            e,
            OpKind::Aggregate {
                ty: MUT_CLOS,
                variant: 0,
                fields: Vec::new(),
                active_field: None,
            },
            MUT_CLOS,
            O,
        );
        let _bm = HostMutTestEnv::marker(&mut b, 5001, s_boxmut, vec![raw_r, mclos], UNIT);
        let u = b.op(e, OpKind::Const(ConstTree::Unit), UNIT, O);
        b.terminate(e, RTerm::Return(Some(u)));
        add_fn("effect_mut_ref", item_id, b.finish(), &["mut_pair_clos"]);
        items.insert(item_id, mk_entry("effect_mut_ref", vec![EFFECT_CLOS], UNIT));
    }

    // Closure 4: `click_use_ref(env: (JsValue,), ev: JsValue) -> ()` (only captures `useRef`).
    {
        let item_id = ItemId {
            definition: d_click_cb,
            instantiation: CB_REF_CLOS.0,
        };
        let mut b = FuncBuilder::new(
            item_id,
            HostMutTestEnv::sig(vec![CB_REF_CLOS, JS_VAL], UNIT),
        );
        let _env_p = b.param(CB_REF_CLOS, O);
        let _ev = b.param(JS_VAL, O);
        let u = b.op(e, OpKind::Const(ConstTree::Unit), UNIT, O);
        b.terminate(e, RTerm::Return(Some(u)));
        add_fn("click_use_ref", item_id, b.finish(), &[]);
        items.insert(
            item_id,
            mk_entry("click_use_ref", vec![CB_REF_CLOS, JS_VAL], UNIT),
        );
    }

    // `use_ref_pair() -> Ref<Pair>`: exact `mires_react::hooks::use_ref` JIR shape
    // (`react::useRef(null)` + `PropGet("current")` + lazy `BoxNew` + `PropSet("current")` + merge).
    let use_ref_pair_id = HostMutTestEnv::item_id(5100);
    {
        let mut b = FuncBuilder::new(use_ref_pair_id, HostMutTestEnv::sig(vec![], REF_HANDLE));
        let bb_init = b.block();
        let bb_else = b.block();
        let bb_join = b.block();
        let join_box = b.block_param(bb_join, JS_VAL, O);

        let null_v = HostMutTestEnv::marker(&mut b, 5101, env.s_null, vec![], JS_VAL);
        let ref_obj =
            HostMutTestEnv::ext(&mut b, 5102, env.s_use_ref, env.use_ref_bytes, vec![null_v]);
        let k_cur = env.const_str(&mut b, env.s_current);
        let cur = HostMutTestEnv::marker(&mut b, 5103, env.s_propget, vec![ref_obj, k_cur], JS_VAL);
        let is_null = HostMutTestEnv::marker(&mut b, 5104, s_is_null, vec![cur], BOOL);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: is_null,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(bb_init),
                }],
                default: BlockTarget::bare(bb_else),
            },
        );

        let z0 = b.op(
            bb_init,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let init_pair = b.op(
            bb_init,
            OpKind::Aggregate {
                ty: PAIR,
                variant: 0,
                fields: vec![z0, z0],
                active_field: None,
            },
            PAIR,
            O,
        );
        let fresh_box = b.op(
            bb_init,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(5105),
                    link_name: s_boxnew,
                },
                args: vec![init_pair],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_boxnew,
                    def: HostMutTestEnv::item_id(5105).definition,
                    helpers: Vec::new(),
                }),
            },
            JS_VAL,
            O,
        );
        b.effect(
            bb_init,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(5106),
                    link_name: env.s_propset,
                },
                args: vec![ref_obj, k_cur, fresh_box],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: env.s_propset,
                    def: HostMutTestEnv::item_id(5106).definition,
                    helpers: Vec::new(),
                }),
            },
            O,
        );
        b.terminate(
            bb_init,
            RTerm::Goto(BlockTarget {
                block: bb_join,
                args: vec![fresh_box],
            }),
        );

        b.terminate(
            bb_else,
            RTerm::Goto(BlockTarget {
                block: bb_join,
                args: vec![cur],
            }),
        );

        let wrapped = b.op(
            bb_join,
            OpKind::Aggregate {
                ty: REF_HANDLE,
                variant: 0,
                fields: vec![join_box],
                active_field: None,
            },
            REF_HANDLE,
            O,
        );
        b.terminate(bb_join, RTerm::Return(Some(wrapped)));
        add_fn("use_ref_pair", use_ref_pair_id, b.finish(), &[]);
    }

    // Component A: `comp_inline_ref_with_ref` — `use_ref_pair()` + `BoxRef(r, read_a_clos)` +
    // `useEffect(move || r.with_mut(...))` + `jsx("div", { children: val })`.
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(5200),
            HostMutTestEnv::sig(vec![], JS_VAL),
        );
        let _c0 = env.emit_c0(&mut b, 5201);
        let r = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: use_ref_pair_id,
                    link_name: s_use_ref_pair,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            REF_HANDLE,
            O,
        );
        let r_raw = b.op(
            e,
            OpKind::Field {
                base: r,
                variant: None,
                field: 0,
            },
            JS_VAL,
            O,
        );
        let clos = b.op(
            e,
            OpKind::Aggregate {
                ty: READ_A_CLOS,
                variant: 0,
                fields: Vec::new(),
                active_field: None,
            },
            READ_A_CLOS,
            O,
        );
        let val = HostMutTestEnv::marker(&mut b, 5202, s_boxref, vec![r_raw, clos], U32);
        let eff_env = b.op(
            e,
            OpKind::Aggregate {
                ty: EFFECT_CLOS,
                variant: 0,
                fields: vec![r],
                active_field: None,
            },
            EFFECT_CLOS,
            O,
        );
        let eff_cb = HostMutTestEnv::marker(&mut b, 5203, s_cb0, vec![eff_env], JS_VAL);
        let deps = HostMutTestEnv::marker(&mut b, 5204, env.s_arrlit, vec![], JS_VAL);
        let _eff = HostMutTestEnv::ext(
            &mut b,
            5205,
            s_use_effect,
            use_effect_bytes,
            vec![eff_cb, deps],
        );
        let val_js = HostMutTestEnv::marker(&mut b, 5206, s_erase, vec![val], JS_VAL);
        let k_ch = env.const_str(&mut b, env.s_children);
        let props = HostMutTestEnv::marker(&mut b, 5207, env.s_objlit, vec![k_ch, val_js], JS_VAL);
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 5208, env.s_jsx, env.jsx_bytes, vec![div, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn(
            "comp_inline_ref_with_ref",
            HostMutTestEnv::item_id(5200),
            b.finish(),
            &["use_ref_pair", "read_a_clos", "effect_mut_ref"],
        );
    }

    // Component B: `comp_ref_prop_child(r: Ref<Pair>)` — receives `Ref<Pair>` as prop without
    // calling `use_ref` or `BoxMut` locally; must STILL refuse caching `BoxRef(r, read_a_clos)`.
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(5300),
            HostMutTestEnv::sig(vec![REF_HANDLE], JS_VAL),
        );
        let r = b.param(REF_HANDLE, O);
        let _c0 = env.emit_c0(&mut b, 5301);
        let r_raw = b.op(
            e,
            OpKind::Field {
                base: r,
                variant: None,
                field: 0,
            },
            JS_VAL,
            O,
        );
        let clos = b.op(
            e,
            OpKind::Aggregate {
                ty: READ_A_CLOS,
                variant: 0,
                fields: Vec::new(),
                active_field: None,
            },
            READ_A_CLOS,
            O,
        );
        let val = HostMutTestEnv::marker(&mut b, 5302, s_boxref, vec![r_raw, clos], U32);
        let val_js = HostMutTestEnv::marker(&mut b, 5303, s_erase, vec![val], JS_VAL);
        let k_ch = env.const_str(&mut b, env.s_children);
        let props = HostMutTestEnv::marker(&mut b, 5304, env.s_objlit, vec![k_ch, val_js], JS_VAL);
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 5305, env.s_jsx, env.jsx_bytes, vec![div, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn(
            "comp_ref_prop_child",
            HostMutTestEnv::item_id(5300),
            b.finish(),
            &["read_a_clos"],
        );
    }

    // Component C: `comp_state_with_ref` — `State<Pair>` from `use_state` calling
    // `BoxRef(st, read_a_clos)`: MUST STILL memoize `BoxRef` cleanly (zero drift!).
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(5400),
            HostMutTestEnv::sig(vec![], JS_VAL),
        );
        let _c0 = env.emit_c0(&mut b, 5401);
        let null_v = HostMutTestEnv::marker(&mut b, 5402, env.s_null, vec![], JS_VAL);
        let pair = HostMutTestEnv::ext(
            &mut b,
            5403,
            env.s_use_state,
            env.use_state_bytes,
            vec![null_v],
        );
        let idx0 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let raw_st = HostMutTestEnv::marker(&mut b, 5404, env.s_slotget, vec![pair, idx0], JS_VAL);
        let st = b.op(
            e,
            OpKind::Aggregate {
                ty: STATE_HANDLE,
                variant: 0,
                fields: vec![raw_st],
                active_field: None,
            },
            STATE_HANDLE,
            O,
        );
        let st_raw = b.op(
            e,
            OpKind::Field {
                base: st,
                variant: None,
                field: 0,
            },
            JS_VAL,
            O,
        );
        let clos = b.op(
            e,
            OpKind::Aggregate {
                ty: READ_A_CLOS,
                variant: 0,
                fields: Vec::new(),
                active_field: None,
            },
            READ_A_CLOS,
            O,
        );
        let val = HostMutTestEnv::marker(&mut b, 5405, s_boxref, vec![st_raw, clos], U32);
        let val_js = HostMutTestEnv::marker(&mut b, 5406, s_erase, vec![val], JS_VAL);
        let k_ch = env.const_str(&mut b, env.s_children);
        let props = HostMutTestEnv::marker(&mut b, 5407, env.s_objlit, vec![k_ch, val_js], JS_VAL);
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 5408, env.s_jsx, env.jsx_bytes, vec![div, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn(
            "comp_state_with_ref",
            HostMutTestEnv::item_id(5400),
            b.finish(),
            &["read_a_clos"],
        );
    }

    // Component D: `comp_ref_callback_only` — `react::useRef(null)` captured ONLY by `onClick`
    // callback (never read during render): `r` MUST STAY `stable` -> 0-dep `c(1)`!
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(5500),
            HostMutTestEnv::sig(vec![], JS_VAL),
        );
        let _c0 = env.emit_c0(&mut b, 5501);
        let null_v = HostMutTestEnv::marker(&mut b, 5502, env.s_null, vec![], JS_VAL);
        let r = HostMutTestEnv::ext(&mut b, 5503, env.s_use_ref, env.use_ref_bytes, vec![null_v]);
        let cb_env = b.op(
            e,
            OpKind::Aggregate {
                ty: CB_REF_CLOS,
                variant: 0,
                fields: vec![r],
                active_field: None,
            },
            CB_REF_CLOS,
            O,
        );
        let cb = HostMutTestEnv::marker(&mut b, 5504, s_cb1, vec![cb_env], JS_VAL);
        let k_oc = env.const_str(&mut b, env.s_onclick);
        let props = HostMutTestEnv::marker(&mut b, 5505, env.s_objlit, vec![k_oc, cb], JS_VAL);
        let btn = env.const_str(&mut b, env.s_button);
        let el = HostMutTestEnv::ext(&mut b, 5506, env.s_jsx, env.jsx_bytes, vec![btn, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn(
            "comp_ref_callback_only",
            HostMutTestEnv::item_id(5500),
            b.finish(),
            &["click_use_ref"],
        );
    }

    let heap = HeapPlan::default();
    let _outcome = super::run(&mut table, &mut funcs, &live, &items, &heap);

    let boxref_block_in = |name: &str| -> RBlockId {
        let jn = JsName::from(name);
        let out_fn = funcs[&jn].as_ref().unwrap();
        let out_ins = table[&jn].jir.interns().unwrap();
        out_fn
            .verify(&out_ins.types)
            .unwrap_or_else(|err| panic!("{name} verifies: {err:?}"));
        for (bi, blk) in out_fn.blocks.iter_enumerated() {
            for op in blk.all_ops() {
                if call_host_intrinsic(op, out_ins) == Some(HostIntrinsic::BoxRef) {
                    return bi;
                }
            }
        }
        panic!("{name} missing BoxRef");
    };
    let cache_slots_in = |name: &str| -> Option<usize> {
        let jn = JsName::from(name);
        let out_fn = funcs[&jn].as_ref().unwrap();
        let out_ins = table[&jn].jir.interns().unwrap();
        out_fn
            .verify(&out_ins.types)
            .unwrap_or_else(|err| panic!("{name} verifies: {err:?}"));
        HostMutTestEnv::cache_size_in(out_fn, out_ins)
    };

    assert_eq!(
        boxref_block_in("comp_inline_ref_with_ref"),
        RBlockId(0),
        "BoxRef on use_ref handle must stay unconditional in entry block (never cached on ref identity)"
    );
    assert_eq!(
        cache_slots_in("comp_inline_ref_with_ref"),
        Some(2),
        "downstream JSX must still cache on the read u32 result (c(2)), never on 0 deps or BoxRef scope"
    );

    assert_eq!(
        boxref_block_in("comp_ref_prop_child"),
        RBlockId(0),
        "BoxRef on Ref<Pair> prop must stay unconditional in entry block"
    );
    assert_eq!(
        cache_slots_in("comp_ref_prop_child"),
        Some(2),
        "downstream JSX in Ref prop child must cache on read u32 result (c(2))"
    );

    assert_ne!(
        boxref_block_in("comp_state_with_ref"),
        RBlockId(0),
        "State::with BoxRef on immutable use_state handle must STILL move into a memo miss block"
    );
    assert_eq!(
        cache_slots_in("comp_state_with_ref"),
        Some(2),
        "State::with BoxRef scope merges cleanly into its single-use parent JSX scope (c(2))"
    );

    assert_eq!(
        cache_slots_in("comp_ref_callback_only"),
        Some(1),
        "useRef captured ONLY by on_click callback must stay render-invariant (0-dep c(1))"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end PreAbi fixture covering custom hook use_previous_ref, uninlined BoxRef/BoxVal helpers, and nested mutable ref reads inside State::with"
)]
fn custom_hook_use_previous_ref_and_uninlined_boxref_helpers_fail_closed() {
    let mut env = HostMutTestEnv::new();
    let e = FuncBuilder::ENTRY;

    const REF_U32: TypeId = TypeId(940);
    const MUT_REF_U32: TypeId = TypeId(941);
    const READ_CLOS: TypeId = TypeId(942);
    const MUT_CLOS: TypeId = TypeId(943);
    const EFF_CLOS: TypeId = TypeId(944);
    const OUTER_STATE_CLOS: TypeId = TypeId(945);

    let d_read = DefinitionId {
        crate_id: 10,
        local_hash: 1,
    };
    let d_mut = DefinitionId {
        crate_id: 10,
        local_hash: 2,
    };
    let d_eff = DefinitionId {
        crate_id: 10,
        local_hash: 3,
    };
    let d_outer = DefinitionId {
        crate_id: 10,
        local_hash: 4,
    };

    let mk_entry = |name: &str, args: Vec<TypeId>, res: TypeId| ItemEntry {
        name: name.to_owned(),
        params: Some(args.len()),
        result: Some(res),
        arguments: args,
        caller_location: false,
        caller_location_def: None,
        is_core: false,
        is_zst_closure_receiver: false,
        standard: None,
    };

    env.interns.intern_type(TypeDescriptor {
        id: REF_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(REF_U32),
    });
    env.interns.intern_type(TypeDescriptor {
        id: MUT_REF_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(MUT_REF_U32),
    });
    env.interns.intern_type(TypeDescriptor {
        id: READ_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: d_read,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(READ_CLOS),
    });
    env.interns.intern_type(TypeDescriptor {
        id: MUT_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: d_mut,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(MUT_CLOS),
    });
    env.interns.intern_type(TypeDescriptor {
        id: EFF_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: d_eff,
            upvars: vec![JS_VAL],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(EFF_CLOS),
    });
    env.interns.intern_type(TypeDescriptor {
        id: OUTER_STATE_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: d_outer,
            upvars: vec![JS_VAL],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(OUTER_STATE_CLOS),
    });

    let s_boxref = env.interns.intern_str(HostIntrinsic::BoxRef.section_name());
    let s_boxval = env.interns.intern_str(HostIntrinsic::BoxVal.section_name());
    let s_boxmut = env.interns.intern_str(HostIntrinsic::BoxMut.section_name());
    let s_erase = env.interns.intern_str(HostIntrinsic::Erase.section_name());
    let s_cb0 = env
        .interns
        .intern_str(HostIntrinsic::Callback0.section_name());
    let s_use_effect = env.interns.intern_str("useEffect");
    let use_effect_bytes = env
        .interns
        .intern_bytes(&encode_extern("react", "useEffect"));
    let s_read_helper = env.interns.intern_str("read_ref_helper");
    let s_boxval_helper = env.interns.intern_str("get_ref_val");

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut live: BTreeSet<JsName> = BTreeSet::new();
    let mut items = ItemIndex::new();
    // Register `react/compiler-runtime::c` in `live` so `custom_hooks.rs` runs.
    live.insert(JsName::new(mires_jsast::host::extern_import_name(
        "react/compiler-runtime",
        "c",
    )));
    let mut add_fn = |name: &str, item_id: ItemId, func: Func, deps: &[&str]| {
        let jn = JsName::new(name.to_owned());
        table.insert(jn.clone(), mk_item(name, item_id, &env.interns, deps));
        let verified = func
            .into_verified::<PreAbi>(&env.interns.types)
            .unwrap_or_else(|err| panic!("{name} verifies: {err:?}"));
        funcs.insert(jn.clone(), Ok(verified));
        live.insert(jn);
    };

    // Nontrivial `read_u32_clos(env, x: &u32) -> u32`.
    {
        let item_id = ItemId {
            definition: d_read,
            instantiation: READ_CLOS.0,
        };
        let mut b = FuncBuilder::new(item_id, HostMutTestEnv::sig(vec![READ_CLOS, REF_U32], U32));
        let _ep = b.param(READ_CLOS, O);
        let x = b.param(REF_U32, O);
        let mut acc = b.op(e, OpKind::Deref(x), U32, O);
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        for _ in 0..8 {
            acc = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc,
                    r: one,
                    ty: U32,
                },
                U32,
                O,
            );
        }
        b.terminate(e, RTerm::Return(Some(acc)));
        add_fn("read_u32_clos", item_id, b.finish(), &[]);
        items.insert(
            item_id,
            mk_entry("read_u32_clos", vec![READ_CLOS, REF_U32], U32),
        );
    }

    // `mut_u32_clos(env, x: &mut u32) -> ()`.
    {
        let item_id = ItemId {
            definition: d_mut,
            instantiation: MUT_CLOS.0,
        };
        let mut b = FuncBuilder::new(
            item_id,
            HostMutTestEnv::sig(vec![MUT_CLOS, MUT_REF_U32], UNIT),
        );
        let _ep = b.param(MUT_CLOS, O);
        let _x = b.param(MUT_REF_U32, O);
        let u = b.op(e, OpKind::Const(ConstTree::Unit), UNIT, O);
        b.terminate(e, RTerm::Return(Some(u)));
        add_fn("mut_u32_clos", item_id, b.finish(), &[]);
        items.insert(
            item_id,
            mk_entry("mut_u32_clos", vec![MUT_CLOS, MUT_REF_U32], UNIT),
        );
    }

    // `eff_set_ref(env: (JsValue,)) -> ()` calling `BoxMut(env.0, mut_u32_clos)`.
    {
        let item_id = ItemId {
            definition: d_eff,
            instantiation: EFF_CLOS.0,
        };
        let mut b = FuncBuilder::new(item_id, HostMutTestEnv::sig(vec![EFF_CLOS], UNIT));
        let ep = b.param(EFF_CLOS, O);
        let r = b.op(
            e,
            OpKind::Field {
                base: ep,
                variant: None,
                field: 0,
            },
            JS_VAL,
            O,
        );
        let mclos = b.op(
            e,
            OpKind::Aggregate {
                ty: MUT_CLOS,
                variant: 0,
                fields: Vec::new(),
                active_field: None,
            },
            MUT_CLOS,
            O,
        );
        let _bm = HostMutTestEnv::marker(&mut b, 6001, s_boxmut, vec![r, mclos], UNIT);
        let u = b.op(e, OpKind::Const(ConstTree::Unit), UNIT, O);
        b.terminate(e, RTerm::Return(Some(u)));
        add_fn("eff_set_ref", item_id, b.finish(), &["mut_u32_clos"]);
        items.insert(item_id, mk_entry("eff_set_ref", vec![EFF_CLOS], UNIT));
    }

    // Uninlined `render_pure` nontrivial helper `read_ref_helper(r: JsValue) -> u32` calling
    // `BoxRef(r, read_u32_clos)`.
    let read_helper_id = HostMutTestEnv::item_id(6100);
    {
        let mut b = FuncBuilder::new(read_helper_id, HostMutTestEnv::sig(vec![JS_VAL], U32));
        let r = b.param(JS_VAL, O);
        let clos = b.op(
            e,
            OpKind::Aggregate {
                ty: READ_CLOS,
                variant: 0,
                fields: Vec::new(),
                active_field: None,
            },
            READ_CLOS,
            O,
        );
        let res = HostMutTestEnv::marker(&mut b, 6101, s_boxref, vec![r, clos], U32);
        b.terminate(e, RTerm::Return(Some(res)));
        add_fn(
            "read_ref_helper",
            read_helper_id,
            b.finish(),
            &["read_u32_clos"],
        );
    }

    // Uninlined trivial `render_pure` helper `get_ref_val(r: JsValue) -> u32` calling `BoxVal(r)`.
    let boxval_helper_id = HostMutTestEnv::item_id(6150);
    {
        let mut b = FuncBuilder::new(boxval_helper_id, HostMutTestEnv::sig(vec![JS_VAL], U32));
        let r = b.param(JS_VAL, O);
        let res = HostMutTestEnv::marker(&mut b, 6151, s_boxval, vec![r], U32);
        b.terminate(e, RTerm::Return(Some(res)));
        add_fn("get_ref_val", boxval_helper_id, b.finish(), &[]);
    }

    // Nested closure `outer_state_reads_ref(env: (JsValue,), s: &u32) -> u32` calling
    // `BoxRef(env.0, read_u32_clos)` inside a `State::with` closure!
    {
        let item_id = ItemId {
            definition: d_outer,
            instantiation: OUTER_STATE_CLOS.0,
        };
        let mut b = FuncBuilder::new(
            item_id,
            HostMutTestEnv::sig(vec![OUTER_STATE_CLOS, REF_U32], U32),
        );
        let ep = b.param(OUTER_STATE_CLOS, O);
        let s_ref = b.param(REF_U32, O);
        let s_val = b.op(e, OpKind::Deref(s_ref), U32, O);
        let r = b.op(
            e,
            OpKind::Field {
                base: ep,
                variant: None,
                field: 0,
            },
            JS_VAL,
            O,
        );
        let inner_clos = b.op(
            e,
            OpKind::Aggregate {
                ty: READ_CLOS,
                variant: 0,
                fields: Vec::new(),
                active_field: None,
            },
            READ_CLOS,
            O,
        );
        let r_val = HostMutTestEnv::marker(&mut b, 6181, s_boxref, vec![r, inner_clos], U32);
        let sum = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s_val,
                r: r_val,
                ty: U32,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(sum)));
        add_fn(
            "outer_state_reads_ref",
            item_id,
            b.finish(),
            &["read_u32_clos"],
        );
        items.insert(
            item_id,
            mk_entry(
                "outer_state_reads_ref",
                vec![OUTER_STATE_CLOS, REF_U32],
                U32,
            ),
        );
    }

    // Custom hook 1: `use_previous_ref(v: u32) -> u32` (`useRef` + `BoxRef` + `useEffect` calling `BoxMut`).
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(6200),
            HostMutTestEnv::sig(vec![U32], U32),
        );
        let v = b.param(U32, O);
        let null_v = HostMutTestEnv::marker(&mut b, 6201, env.s_null, vec![], JS_VAL);
        let r = HostMutTestEnv::ext(&mut b, 6202, env.s_use_ref, env.use_ref_bytes, vec![null_v]);
        let clos = b.op(
            e,
            OpKind::Aggregate {
                ty: READ_CLOS,
                variant: 0,
                fields: Vec::new(),
                active_field: None,
            },
            READ_CLOS,
            O,
        );
        let p = HostMutTestEnv::marker(&mut b, 6203, s_boxref, vec![r, clos], U32);
        let eff_env = b.op(
            e,
            OpKind::Aggregate {
                ty: EFF_CLOS,
                variant: 0,
                fields: vec![r],
                active_field: None,
            },
            EFF_CLOS,
            O,
        );
        let eff_cb = HostMutTestEnv::marker(&mut b, 6204, s_cb0, vec![eff_env], JS_VAL);
        let v_js = HostMutTestEnv::marker(&mut b, 6205, s_erase, vec![v], JS_VAL);
        let deps = HostMutTestEnv::marker(&mut b, 6206, env.s_arrlit, vec![v_js], JS_VAL);
        let _eff = HostMutTestEnv::ext(
            &mut b,
            6207,
            s_use_effect,
            use_effect_bytes,
            vec![eff_cb, deps],
        );
        b.terminate(e, RTerm::Return(Some(p)));
        add_fn(
            "use_previous_ref",
            HostMutTestEnv::item_id(6200),
            b.finish(),
            &["read_u32_clos", "eff_set_ref"],
        );
    }

    // Custom hook 2: `use_previous_ref_via_helper(v: u32) -> u32` calling uninlined `read_ref_helper(r)`.
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(6250),
            HostMutTestEnv::sig(vec![U32], U32),
        );
        let _v = b.param(U32, O);
        let null_v = HostMutTestEnv::marker(&mut b, 6251, env.s_null, vec![], JS_VAL);
        let r = HostMutTestEnv::ext(&mut b, 6252, env.s_use_ref, env.use_ref_bytes, vec![null_v]);
        let p = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: read_helper_id,
                    link_name: s_read_helper,
                },
                args: vec![r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(p)));
        add_fn(
            "use_previous_ref_via_helper",
            HostMutTestEnv::item_id(6250),
            b.finish(),
            &["read_ref_helper"],
        );
    }

    // Custom hook 3 (positive control): `use_derived_state(st: JsValue) -> u32` (`useState` + `BoxRef(st)`).
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(6300),
            HostMutTestEnv::sig(vec![JS_VAL], U32),
        );
        let st = b.param(JS_VAL, O);
        let null_v = HostMutTestEnv::marker(&mut b, 6301, env.s_null, vec![], JS_VAL);
        let _s = HostMutTestEnv::ext(
            &mut b,
            6302,
            env.s_use_state,
            env.use_state_bytes,
            vec![null_v],
        );
        let clos = b.op(
            e,
            OpKind::Aggregate {
                ty: READ_CLOS,
                variant: 0,
                fields: Vec::new(),
                active_field: None,
            },
            READ_CLOS,
            O,
        );
        let derived = HostMutTestEnv::marker(&mut b, 6303, s_boxref, vec![st, clos], U32);
        b.terminate(e, RTerm::Return(Some(derived)));
        add_fn(
            "use_derived_state",
            HostMutTestEnv::item_id(6300),
            b.finish(),
            &["read_u32_clos"],
        );
    }

    // Component 1: `comp_call_helper` — passes `useRef` handle to uninlined `read_ref_helper(r)`.
    // Result MUST NOT be marked `stable` and helper call MUST NOT be cached or absorbed into JSX!
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(6400),
            HostMutTestEnv::sig(vec![], JS_VAL),
        );
        let _c0 = env.emit_c0(&mut b, 6401);
        let null_v = HostMutTestEnv::marker(&mut b, 6402, env.s_null, vec![], JS_VAL);
        let r = HostMutTestEnv::ext(&mut b, 6403, env.s_use_ref, env.use_ref_bytes, vec![null_v]);
        let p = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: read_helper_id,
                    link_name: s_read_helper,
                },
                args: vec![r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );
        let p_js = HostMutTestEnv::marker(&mut b, 6404, s_erase, vec![p], JS_VAL);
        let k_ch = env.const_str(&mut b, env.s_children);
        let props = HostMutTestEnv::marker(&mut b, 6405, env.s_objlit, vec![k_ch, p_js], JS_VAL);
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 6406, env.s_jsx, env.jsx_bytes, vec![div, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn(
            "comp_call_helper",
            HostMutTestEnv::item_id(6400),
            b.finish(),
            &["read_ref_helper"],
        );
    }

    // Component 2: `comp_call_boxval_helper` — passes `useRef` handle to trivial `get_ref_val(r)`.
    // MUST NOT be absorbed into JSX!
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(6450),
            HostMutTestEnv::sig(vec![], JS_VAL),
        );
        let _c0 = env.emit_c0(&mut b, 6451);
        let null_v = HostMutTestEnv::marker(&mut b, 6452, env.s_null, vec![], JS_VAL);
        let r = HostMutTestEnv::ext(&mut b, 6453, env.s_use_ref, env.use_ref_bytes, vec![null_v]);
        let p = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: boxval_helper_id,
                    link_name: s_boxval_helper,
                },
                args: vec![r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );
        let p_js = HostMutTestEnv::marker(&mut b, 6454, s_erase, vec![p], JS_VAL);
        let k_ch = env.const_str(&mut b, env.s_children);
        let props = HostMutTestEnv::marker(&mut b, 6455, env.s_objlit, vec![k_ch, p_js], JS_VAL);
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 6456, env.s_jsx, env.jsx_bytes, vec![div, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn(
            "comp_call_boxval_helper",
            HostMutTestEnv::item_id(6450),
            b.finish(),
            &["get_ref_val"],
        );
    }

    // Component 3: `comp_nested_ref_in_state` — outer `BoxRef(st, |s| *s + r.with_ref(...))`.
    // Outer `BoxRef` MUST NOT be cached because its closure reads a mutable `useRef` handle!
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(6500),
            HostMutTestEnv::sig(vec![], JS_VAL),
        );
        let _c0 = env.emit_c0(&mut b, 6501);
        let null_v = HostMutTestEnv::marker(&mut b, 6502, env.s_null, vec![], JS_VAL);
        let pair = HostMutTestEnv::ext(
            &mut b,
            6503,
            env.s_use_state,
            env.use_state_bytes,
            vec![null_v],
        );
        let idx0 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let st = HostMutTestEnv::marker(&mut b, 6504, env.s_slotget, vec![pair, idx0], JS_VAL);
        let r = HostMutTestEnv::ext(&mut b, 6505, env.s_use_ref, env.use_ref_bytes, vec![null_v]);
        let outer_env = b.op(
            e,
            OpKind::Aggregate {
                ty: OUTER_STATE_CLOS,
                variant: 0,
                fields: vec![r],
                active_field: None,
            },
            OUTER_STATE_CLOS,
            O,
        );
        let sum = HostMutTestEnv::marker(&mut b, 6506, s_boxref, vec![st, outer_env], U32);
        let sum_js = HostMutTestEnv::marker(&mut b, 6507, s_erase, vec![sum], JS_VAL);
        let k_ch = env.const_str(&mut b, env.s_children);
        let props = HostMutTestEnv::marker(&mut b, 6508, env.s_objlit, vec![k_ch, sum_js], JS_VAL);
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 6509, env.s_jsx, env.jsx_bytes, vec![div, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn(
            "comp_nested_ref_in_state",
            HostMutTestEnv::item_id(6500),
            b.finish(),
            &["outer_state_reads_ref"],
        );
    }

    // Check `ProgramReactFacts` + `FunctionReactAnalysis` before rewriting.
    let facts = super::analysis::analyze_program(&table, &funcs, &live, &items);
    assert!(
        !facts
            .hook_returns
            .contains_key(&JsName::from("use_previous_ref")),
        "use_previous_ref must remain HookReturnSummary::Reactive"
    );
    assert!(
        !facts
            .hook_returns
            .contains_key(&JsName::from("use_previous_ref_via_helper")),
        "use_previous_ref_via_helper calling render_pure BoxRef helper on useRef must remain Reactive"
    );
    {
        let jn = JsName::from("comp_call_helper");
        let f = funcs[&jn].as_ref().unwrap();
        let ins = table[&jn].jir.interns().unwrap();
        let an = super::analysis::FunctionReactAnalysis::analyze(f, ins, &items, &facts);
        let mut r_val = None;
        let mut p_val = None;
        for op in &f.blocks[RBlockId(0)].plain_ops {
            if super::mutable_box::is_direct_use_ref_call(op, ins) {
                r_val = op.result;
            }
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                ..
            } = &op.kind
            {
                if ins.str(*link_name) == Some("read_ref_helper") {
                    p_val = op.result;
                }
            }
        }
        assert!(
            an.stable_values[r_val.expect("useRef result")],
            "useRef handle itself must remain stable_values == true"
        );
        assert!(
            !an.stable_values[p_val.expect("read_ref_helper result")],
            "render_pure BoxRef helper reading useRef handle must NEVER be marked stable"
        );
    }

    let heap = HeapPlan::default();
    let _outcome = super::run(&mut table, &mut funcs, &live, &items, &heap);

    let cache_slots_in = |name: &str| -> Option<usize> {
        let jn = JsName::from(name);
        let out_fn = funcs[&jn].as_ref().unwrap();
        let out_ins = table[&jn].jir.interns().unwrap();
        out_fn
            .verify(&out_ins.types)
            .unwrap_or_else(|err| panic!("{name} verifies: {err:?}"));
        HostMutTestEnv::cache_size_in(out_fn, out_ins)
    };
    let find_call_block = |fn_name: &str, callee: &str| -> RBlockId {
        let jn = JsName::from(fn_name);
        let out_fn = funcs[&jn].as_ref().unwrap();
        let out_ins = table[&jn].jir.interns().unwrap();
        for (bi, blk) in out_fn.blocks.iter_enumerated() {
            for op in blk.all_ops() {
                if let OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    ..
                } = &op.kind
                {
                    if out_ins.str(*link_name) == Some(callee) {
                        return bi;
                    }
                }
            }
        }
        panic!("{fn_name} missing call to {callee}");
    };

    assert_eq!(
        cache_slots_in("use_previous_ref"),
        None,
        "custom hook use_previous_ref reading useRef via BoxRef must NOT be memoized"
    );
    assert_eq!(
        cache_slots_in("use_previous_ref_via_helper"),
        None,
        "custom hook reading useRef via render_pure BoxRef helper must NOT be memoized"
    );
    assert_eq!(
        cache_slots_in("use_derived_state"),
        Some(2),
        "custom hook reading reactive State handle via BoxRef must STILL memoize (c(2))"
    );

    assert_eq!(
        find_call_block("comp_call_helper", "read_ref_helper"),
        RBlockId(0),
        "uninlined render_pure BoxRef helper on useRef must stay in entry block (never cached or absorbed)"
    );
    assert_eq!(
        cache_slots_in("comp_call_helper"),
        Some(2),
        "comp_call_helper JSX must cache on the read u32 result (c(2)), never 0-dep c(1)"
    );

    assert_eq!(
        find_call_block("comp_call_boxval_helper", "get_ref_val"),
        RBlockId(0),
        "uninlined trivial BoxVal helper on useRef must NOT be absorbed into JSX scope"
    );
    assert_eq!(
        cache_slots_in("comp_call_boxval_helper"),
        Some(2),
        "comp_call_boxval_helper JSX must cache on the read u32 result (c(2))"
    );

    {
        let jn = JsName::from("comp_nested_ref_in_state");
        let out_fn = funcs[&jn].as_ref().unwrap();
        let out_ins = table[&jn].jir.interns().unwrap();
        let mut boxref_bb = None;
        for (bi, blk) in out_fn.blocks.iter_enumerated() {
            for op in blk.all_ops() {
                if call_host_intrinsic(op, out_ins) == Some(HostIntrinsic::BoxRef) {
                    boxref_bb = Some(bi);
                }
            }
        }
        assert_eq!(
            boxref_bb,
            Some(RBlockId(0)),
            "outer State::with BoxRef whose closure reads a mutable useRef must NOT be cached"
        );
        assert_eq!(
            cache_slots_in("comp_nested_ref_in_state"),
            Some(2),
            "comp_nested_ref_in_state JSX must cache only on the read sum u32 (c(2))"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "PreAbi unit test verifying BoxRef/BoxAlive non-Freeze payload rejection while Freeze struct and Rc<Freeze> preserve memoization"
)]
fn boxref_non_freeze_payload_not_cached_while_freeze_pair_and_rc_freeze_memoize() {
    use crate::jir::types::{
        FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, StructCandidate, StructMeta,
        TransparentField,
    };

    let mut env = HostMutTestEnv::new();
    let e = FuncBuilder::ENTRY;
    let s_boxref = env.interns.intern_str(HostIntrinsic::BoxRef.section_name());
    let s_boxalive = env
        .interns
        .intern_str(HostIntrinsic::BoxAlive.section_name());
    let s_pair = env.interns.intern_str("Pair");
    let s_a = env.interns.intern_str("a");
    let s_b = env.interns.intern_str("b");
    let s_cell = env.interns.intern_str("Cell");
    let s_ucell = env.interns.intern_str("UnsafeCell");
    let s_value = env.interns.intern_str("value");
    let s_hbox = env.interns.intern_str("HostBox");
    let s_handle = env.interns.intern_str("handle");
    let s_rc = env.interns.intern_str("Rc");

    const PAIR: TypeId = TypeId(40);
    const REF_PAIR: TypeId = TypeId(41);
    const UNSAFE_CELL_U32: TypeId = TypeId(42);
    const CELL_U32: TypeId = TypeId(43);
    const REF_CELL_U32: TypeId = TypeId(44);
    const HOST_BOX_U32: TypeId = TypeId(45);
    const REF_HOST_BOX_U32: TypeId = TypeId(46);
    const RC_PAIR: TypeId = TypeId(47);
    const REF_RC_PAIR: TypeId = TypeId(48);
    const RC_CELL: TypeId = TypeId(49);
    const REF_RC_CELL: TypeId = TypeId(50);
    const CLOS_PAIR: TypeId = TypeId(51);
    const CLOS_CELL: TypeId = TypeId(52);
    const CLOS_HBOX: TypeId = TypeId(53);
    const CLOS_RC_PAIR: TypeId = TypeId(54);
    const CLOS_RC_CELL: TypeId = TypeId(55);

    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let nz8 = std::num::NonZeroU64::new(8).unwrap();

    let mk_entry = |name: &str, args: Vec<TypeId>, res: TypeId| ItemEntry {
        name: name.to_owned(),
        params: Some(args.len()),
        result: Some(res),
        arguments: args,
        caller_location: false,
        caller_location_def: None,
        is_core: false,
        is_zst_closure_receiver: false,
        standard: None,
    };

    env.interns.intern_type(TypeDescriptor {
        id: PAIR,
        name: Some(s_pair),
        kind: TypeKind::Adt {
            def: synthetic_def(7001),
            args: Vec::new(),
            kind: AdtKind::Struct {
                name: s_pair,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_a),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_b),
                        ty: U32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
        },
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts::plain(PAIR),
    });
    env.interns.intern_type(TypeDescriptor {
        id: UNSAFE_CELL_U32,
        name: Some(s_ucell),
        kind: TypeKind::Adt {
            def: synthetic_def(7002),
            args: vec![U32],
            kind: AdtKind::Struct {
                name: s_ucell,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_value),
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: U32,
            }),
            ..JsFacts::plain(U32)
        },
    });
    env.interns.intern_type(TypeDescriptor {
        id: CELL_U32,
        name: Some(s_cell),
        kind: TypeKind::Adt {
            def: synthetic_def(7003),
            args: vec![U32],
            kind: AdtKind::Struct {
                name: s_cell,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_value),
                    ty: UNSAFE_CELL_U32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: UNSAFE_CELL_U32,
            }),
            ..JsFacts::plain(U32)
        },
    });
    env.interns.intern_type(TypeDescriptor {
        id: HOST_BOX_U32,
        name: Some(s_hbox),
        kind: TypeKind::Adt {
            def: synthetic_def(7004),
            args: vec![U32],
            kind: AdtKind::Struct {
                name: s_hbox,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_handle),
                    ty: JS_VAL,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: JS_VAL,
            }),
            peeled: U32,
            ..JsFacts::plain(U32)
        },
    });

    for (rc_id, arg_ty, def_h) in [(RC_PAIR, PAIR, 7005_u64), (RC_CELL, CELL_U32, 7006_u64)] {
        env.interns.intern_type(TypeDescriptor {
            id: rc_id,
            name: Some(s_rc),
            kind: TypeKind::Adt {
                def: synthetic_def(def_h),
                args: vec![arg_ty],
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_value),
                        ty: U32,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
            },
            layout: LayoutFacts::sized(8, nz8),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: U32,
                }),
                ..JsFacts::plain(rc_id)
            },
        });
    }

    for (ref_id, pointee) in [
        (REF_PAIR, PAIR),
        (REF_CELL_U32, CELL_U32),
        (REF_HOST_BOX_U32, HOST_BOX_U32),
        (REF_RC_PAIR, RC_PAIR),
        (REF_RC_CELL, RC_CELL),
    ] {
        env.interns.intern_type(TypeDescriptor {
            id: ref_id,
            name: None,
            kind: TypeKind::Reference {
                mutable: false,
                pointee,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(ref_id),
        });
    }

    let clos_specs = [
        (CLOS_PAIR, REF_PAIR, "clos_pair", 7101_u64),
        (CLOS_CELL, REF_CELL_U32, "clos_cell", 7102_u64),
        (CLOS_HBOX, REF_HOST_BOX_U32, "clos_hbox", 7103_u64),
        (CLOS_RC_PAIR, REF_RC_PAIR, "clos_rc_pair", 7104_u64),
        (CLOS_RC_CELL, REF_RC_CELL, "clos_rc_cell", 7105_u64),
    ];
    for &(cid, _, _, def_h) in &clos_specs {
        env.interns.intern_type(TypeDescriptor {
            id: cid,
            name: None,
            kind: TypeKind::Closure {
                def: synthetic_def(def_h),
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(cid),
        });
    }

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut live: BTreeSet<JsName> = BTreeSet::new();
    let mut items = ItemIndex::new();
    let mut add_fn = |name: &str, item_id: ItemId, func: Func| {
        let jn = JsName::new(name.to_owned());
        table.insert(jn.clone(), mk_item(name, item_id, &env.interns, &[]));
        let verified = func
            .into_verified::<PreAbi>(&env.interns.types)
            .unwrap_or_else(|err| panic!("{name} verifies: {err:?}"));
        funcs.insert(jn.clone(), Ok(verified));
        live.insert(jn);
    };

    // Build nontrivial pure closure bodies for each payload type.
    for &(cid, ref_ty, cname, def_h) in &clos_specs {
        let item_id = ItemId {
            definition: synthetic_def(def_h),
            instantiation: cid.0,
        };
        let mut b = FuncBuilder::new(item_id, HostMutTestEnv::sig(vec![cid, ref_ty], U32));
        let _env_p = b.param(cid, O);
        let _payload = b.param(ref_ty, O);
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        let mut acc = one;
        for _ in 0..8 {
            acc = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc,
                    r: one,
                    ty: U32,
                },
                U32,
                O,
            );
        }
        b.terminate(e, RTerm::Return(Some(acc)));
        add_fn(cname, item_id, b.finish());
        items.insert(item_id, mk_entry(cname, vec![cid, ref_ty], U32));
    }

    // Build components calling `BoxRef(state, clos)` and rendering `<div>{val}</div>`.
    let comp_specs = [
        ("comp_state_pair", CLOS_PAIR, 7201_u64),
        ("comp_state_cell", CLOS_CELL, 7202_u64),
        ("comp_state_host_box", CLOS_HBOX, 7203_u64),
        ("comp_state_rc_pair", CLOS_RC_PAIR, 7204_u64),
        ("comp_state_rc_cell", CLOS_RC_CELL, 7205_u64),
    ];
    for &(comp_name, cid, hash) in &comp_specs {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(hash),
            HostMutTestEnv::sig(vec![JS_VAL], JS_VAL),
        );
        let state = b.param(JS_VAL, O);
        let _c0 = env.emit_c0(&mut b, hash * 10);
        let clos = b.op(
            e,
            OpKind::Aggregate {
                ty: cid,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            cid,
            O,
        );
        let read_v =
            HostMutTestEnv::marker(&mut b, hash * 10 + 1, s_boxref, vec![state, clos], U32);
        let k_children = env.const_str(&mut b, env.s_children);
        let props = HostMutTestEnv::marker(
            &mut b,
            hash * 10 + 2,
            env.s_objlit,
            vec![k_children, read_v],
            JS_VAL,
        );
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(
            &mut b,
            hash * 10 + 3,
            env.s_jsx,
            env.jsx_bytes,
            vec![div, props],
        );
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn(comp_name, HostMutTestEnv::item_id(hash), b.finish());
    }

    // Component calling `BoxAlive(state)` and rendering `<div>{alive}</div>`.
    {
        let mut b = FuncBuilder::new(
            HostMutTestEnv::item_id(7206),
            HostMutTestEnv::sig(vec![JS_VAL], JS_VAL),
        );
        let state = b.param(JS_VAL, O);
        let _c0 = env.emit_c0(&mut b, 72060);
        let alive = HostMutTestEnv::marker(&mut b, 72061, s_boxalive, vec![state], BOOL);
        let k_children = env.const_str(&mut b, env.s_children);
        let props =
            HostMutTestEnv::marker(&mut b, 72062, env.s_objlit, vec![k_children, alive], JS_VAL);
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 72063, env.s_jsx, env.jsx_bytes, vec![div, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn("comp_box_alive", HostMutTestEnv::item_id(7206), b.finish());
    }

    let heap = HeapPlan::default();
    let _outcome = super::run(&mut table, &mut funcs, &live, &items, &heap);

    let intrinsic_runs_in_entry = |name: &str, intr: HostIntrinsic| -> bool {
        let jn = JsName::from(name);
        let out_fn = funcs[&jn].as_ref().unwrap();
        let out_ins = table[&jn].jir.interns().unwrap();
        out_fn
            .verify(&out_ins.types)
            .unwrap_or_else(|err| panic!("{name} verifies: {err:?}"));
        out_fn.blocks[RBlockId(0)]
            .all_ops()
            .any(|op| call_host_intrinsic(op, out_ins) == Some(intr))
    };

    assert!(
        !intrinsic_runs_in_entry("comp_state_pair", HostIntrinsic::BoxRef),
        "State<Pair> (deeply Freeze) BoxRef MUST still be memoized inside a cache miss block"
    );
    assert!(
        !intrinsic_runs_in_entry("comp_state_rc_pair", HostIntrinsic::BoxRef),
        "State<Rc<Pair>> (Rc of deeply Freeze) BoxRef MUST still be memoized inside a cache miss block"
    );
    assert!(
        intrinsic_runs_in_entry("comp_state_cell", HostIntrinsic::BoxRef),
        "State<Cell<u32>> BoxRef MUST execute unconditionally in entry (never cached on handle identity)"
    );
    assert!(
        intrinsic_runs_in_entry("comp_state_host_box", HostIntrinsic::BoxRef),
        "State<HostBox<u32>> BoxRef MUST execute unconditionally in entry (never cached on handle identity)"
    );
    assert!(
        intrinsic_runs_in_entry("comp_state_rc_cell", HostIntrinsic::BoxRef),
        "State<Rc<Cell<u32>>> BoxRef MUST execute unconditionally in entry (never cached on handle identity)"
    );
    assert!(
        intrinsic_runs_in_entry("comp_box_alive", HostIntrinsic::BoxAlive),
        "BoxAlive MUST execute unconditionally in entry (never cached on handle identity)"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "PreAbi unit test verifying RefEnum variant-0, opaque Ref (RefMap), and opaque HostBox (BoxTls) fail closed while State<Freeze> preserves memoization"
)]
fn ref_enum_variant0_and_opaque_ref_and_host_box_fail_closed_while_state_preserves_memo() {
    use crate::jir::types::{
        EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey, StructMeta, TransparentField,
        VariantDescriptor,
    };

    let mut env = HostMutTestEnv::new();
    let e = FuncBuilder::ENTRY;
    let s_boxref = env.interns.intern_str(HostIntrinsic::BoxRef.section_name());
    let s_boxmut = env.interns.intern_str(HostIntrinsic::BoxMut.section_name());
    let s_read = env.interns.intern_str(HostIntrinsic::Read.section_name());
    let s_use_state = env.interns.intern_str("useState");
    let use_state_bytes = env
        .interns
        .intern_bytes(&encode_extern("react", "useState"));
    let s_use_ref = env.interns.intern_str("useRef");
    let use_ref_bytes = env.interns.intern_bytes(&encode_extern("react", "useRef"));
    let s_map_get = env.interns.intern_str("map_get_ref");
    let map_get_bytes = env.interns.intern_bytes(&encode_extern("host", "mapGet"));
    let s_tls_get = env.interns.intern_str("tls_get_host_box");
    let tls_get_bytes = env.interns.intern_bytes(&encode_extern("host", "tlsGet"));
    let s_use_ref_u32 = env.interns.intern_str("use_ref_u32");
    let s_use_state_u32 = env.interns.intern_str("use_state_u32");
    let s_hb_from_val = env.interns.intern_str("host_box_from_value");
    let s_hb_with_ref = env.interns.intern_str("host_box_with_ref");
    let s_hbox = env.interns.intern_str("HostBox");
    let s_ref = env.interns.intern_str("Ref");
    let s_state = env.interns.intern_str("State");
    let s_slot = env.interns.intern_str("Slot");
    let s_v0 = env.interns.intern_str("A");
    let s_v1 = env.interns.intern_str("B");

    const HOST_BOX_TY: TypeId = TypeId(60);
    const REF_HOST_BOX_TY: TypeId = TypeId(61);
    const REF_TY: TypeId = TypeId(62);
    const STATE_TY: TypeId = TypeId(63);
    const SLOT_ENUM: TypeId = TypeId(64);
    const REF_U32: TypeId = TypeId(65);
    const MUT_REF_U32: TypeId = TypeId(66);
    const READ_CLOS: TypeId = TypeId(67);
    const MUT_CLOS: TypeId = TypeId(68);

    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let nz8 = std::num::NonZeroU64::new(8).unwrap();

    let mk_entry = |name: &str, args: Vec<TypeId>, res: TypeId| ItemEntry {
        name: name.to_owned(),
        params: Some(args.len()),
        result: Some(res),
        arguments: args,
        caller_location: false,
        caller_location_def: None,
        is_core: false,
        is_zst_closure_receiver: false,
        standard: None,
    };

    for (tid, name, def_h) in [
        (HOST_BOX_TY, s_hbox, 8001_u64),
        (REF_TY, s_ref, 8002_u64),
        (STATE_TY, s_state, 8003_u64),
    ] {
        env.interns.intern_type(TypeDescriptor {
            id: tid,
            name: Some(name),
            kind: TypeKind::Adt {
                def: synthetic_def(def_h),
                args: vec![U32],
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: JS_VAL,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                transparent: Some(TransparentField {
                    field: FieldIdx(0),
                    ty: JS_VAL,
                }),
                peeled: U32,
                ..JsFacts::plain(U32)
            },
        });
    }

    env.interns.intern_type(TypeDescriptor {
        id: SLOT_ENUM,
        name: Some(s_slot),
        kind: TypeKind::Adt {
            def: synthetic_def(8004),
            args: Vec::new(),
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_v0,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: REF_TY,
                            offset: 4,
                        }]),
                    },
                    VariantDescriptor {
                        name: s_v1,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32,
                            offset: 4,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
        },
        layout: LayoutFacts::sized(8, nz8),
        js: JsFacts::plain(SLOT_ENUM),
    });

    for (rid, pointee, mutable) in [
        (REF_HOST_BOX_TY, HOST_BOX_TY, false),
        (REF_U32, U32, false),
        (MUT_REF_U32, U32, true),
    ] {
        env.interns.intern_type(TypeDescriptor {
            id: rid,
            name: None,
            kind: TypeKind::Reference { mutable, pointee },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts::plain(rid),
        });
    }

    let d_read = synthetic_def(8101);
    let d_mut = synthetic_def(8102);
    for (cid, def) in [(READ_CLOS, d_read), (MUT_CLOS, d_mut)] {
        env.interns.intern_type(TypeDescriptor {
            id: cid,
            name: None,
            kind: TypeKind::Closure {
                def,
                upvars: Vec::new(),
                fn_pointer_shim: None,
            },
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(cid),
        });
    }

    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    let mut live: BTreeSet<JsName> = BTreeSet::new();
    let c_import = JsName::new(mires_jsast::host::extern_import_name(
        "react/compiler-runtime",
        "c",
    ));
    live.insert(c_import);
    let mut items = ItemIndex::new();
    let mut add_fn = |name: &str, item_id: ItemId, func: Func, deps: &[&str]| {
        let jn = JsName::new(name.to_owned());
        table.insert(jn.clone(), mk_item(name, item_id, &env.interns, deps));
        let verified = func
            .into_verified::<PreAbi>(&env.interns.types)
            .unwrap_or_else(|err| panic!("{name} verifies: {err:?}"));
        funcs.insert(jn.clone(), Ok(verified));
        live.insert(jn);
    };

    // Nontrivial pure `read_u32_clos(env, x: &u32) -> u32`.
    {
        let item_id = ItemId {
            definition: d_read,
            instantiation: READ_CLOS.0,
        };
        let mut b = FuncBuilder::new(item_id, HostMutTestEnv::sig(vec![READ_CLOS, REF_U32], U32));
        let _env_p = b.param(READ_CLOS, O);
        let x = b.param(REF_U32, O);
        let mut acc = b.op(e, OpKind::Deref(x), U32, O);
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            O,
        );
        for _ in 0..8 {
            acc = b.op(
                e,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: acc,
                    r: one,
                    ty: U32,
                },
                U32,
                O,
            );
        }
        b.terminate(e, RTerm::Return(Some(acc)));
        add_fn("read_u32_clos", item_id, b.finish(), &[]);
        items.insert(
            item_id,
            mk_entry("read_u32_clos", vec![READ_CLOS, REF_U32], U32),
        );
    }

    // `mut_u32_clos(env, x: &mut u32) -> ()`.
    {
        let item_id = ItemId {
            definition: d_mut,
            instantiation: MUT_CLOS.0,
        };
        let mut b = FuncBuilder::new(
            item_id,
            HostMutTestEnv::sig(vec![MUT_CLOS, MUT_REF_U32], UNIT),
        );
        let _env_p = b.param(MUT_CLOS, O);
        let _x = b.param(MUT_REF_U32, O);
        let u = b.op(e, OpKind::Const(ConstTree::Unit), UNIT, O);
        b.terminate(e, RTerm::Return(Some(u)));
        add_fn("mut_u32_clos", item_id, b.finish(), &[]);
        items.insert(
            item_id,
            mk_entry("mut_u32_clos", vec![MUT_CLOS, MUT_REF_U32], UNIT),
        );
    }

    // Helper mutating `HostBox<u32>` via `BoxMut` (puts `HostBox` into both `mutable_box_adt_defs`
    // and `host_box_adt_defs`, matching a crate that mutates a `HostBox` in a click handler).
    {
        let item_id = HostMutTestEnv::item_id(8201);
        let mut b = FuncBuilder::new(item_id, HostMutTestEnv::sig(vec![HOST_BOX_TY], UNIT));
        let hb = b.param(HOST_BOX_TY, O);
        let mclos = b.op(
            e,
            OpKind::Aggregate {
                ty: MUT_CLOS,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            MUT_CLOS,
            O,
        );
        let _ = HostMutTestEnv::marker(&mut b, 82011, s_boxmut, vec![hb, mclos], UNIT);
        let u = b.op(e, OpKind::Const(ConstTree::Unit), UNIT, O);
        b.terminate(e, RTerm::Return(Some(u)));
        add_fn("mutate_host_box", item_id, b.finish(), &["mut_u32_clos"]);
    }

    // `use_ref_u32() -> Ref<u32>` (puts `Ref` into dedicated `mutable_box_adt_defs`).
    {
        let item_id = HostMutTestEnv::item_id(8202);
        let mut b = FuncBuilder::new(item_id, HostMutTestEnv::sig(Vec::new(), REF_TY));
        let raw = HostMutTestEnv::ext(&mut b, 82021, s_use_ref, use_ref_bytes, Vec::new());
        let r = b.op(
            e,
            OpKind::Aggregate {
                ty: REF_TY,
                variant: 0,
                active_field: None,
                fields: vec![raw],
            },
            REF_TY,
            O,
        );
        b.terminate(e, RTerm::Return(Some(r)));
        add_fn("use_ref_u32", item_id, b.finish(), &[]);
    }

    // `use_state_u32() -> State<u32>` (non-mutable nominal ADT).
    {
        let item_id = HostMutTestEnv::item_id(8203);
        let mut b = FuncBuilder::new(item_id, HostMutTestEnv::sig(Vec::new(), STATE_TY));
        let raw = HostMutTestEnv::ext(&mut b, 82031, s_use_state, use_state_bytes, Vec::new());
        let st = b.op(
            e,
            OpKind::Aggregate {
                ty: STATE_TY,
                variant: 0,
                active_field: None,
                fields: vec![raw],
            },
            STATE_TY,
            O,
        );
        b.terminate(e, RTerm::Return(Some(st)));
        add_fn("use_state_u32", item_id, b.finish(), &[]);
    }

    // `host_box_from_value(v: JsValue) -> HostBox<u32>` (forwarding helper, as in `mires`).
    {
        let item_id = HostMutTestEnv::item_id(8204);
        let mut b = FuncBuilder::new(item_id, HostMutTestEnv::sig(vec![JS_VAL], HOST_BOX_TY));
        let v = b.param(JS_VAL, O);
        let rd = HostMutTestEnv::marker(&mut b, 82041, s_read, vec![v], JS_VAL);
        let hb = b.op(
            e,
            OpKind::Aggregate {
                ty: HOST_BOX_TY,
                variant: 0,
                active_field: None,
                fields: vec![rd],
            },
            HOST_BOX_TY,
            O,
        );
        b.terminate(e, RTerm::Return(Some(hb)));
        add_fn("host_box_from_value", item_id, b.finish(), &[]);
    }

    // `host_box_with_ref(b: &HostBox<u32>) -> u32` (uninlined render-pure nontrivial reader).
    {
        let item_id = HostMutTestEnv::item_id(8205);
        let mut b = FuncBuilder::new(item_id, HostMutTestEnv::sig(vec![REF_HOST_BOX_TY], U32));
        let hb_ref = b.param(REF_HOST_BOX_TY, O);
        let hb = b.op(e, OpKind::Deref(hb_ref), HOST_BOX_TY, O);
        let clos = b.op(
            e,
            OpKind::Aggregate {
                ty: READ_CLOS,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            READ_CLOS,
            O,
        );
        let out = HostMutTestEnv::marker(&mut b, 82051, s_boxref, vec![hb, clos], U32);
        b.terminate(e, RTerm::Return(Some(out)));
        add_fn("host_box_with_ref", item_id, b.finish(), &["read_u32_clos"]);
    }

    // 1. `comp_ref_enum` (`RefEnum` pattern): `Slot::A(r)` (variant 0!) merged with `Slot::B(n)`
    //    at a block param, projected via `Field { variant: Some(0), field: 0 }`, then `BoxRef`.
    {
        let item_id = HostMutTestEnv::item_id(8301);
        let mut b = FuncBuilder::new(item_id, HostMutTestEnv::sig(vec![BOOL, U32], JS_VAL));
        let cond = b.param(BOOL, O);
        let n = b.param(U32, O);
        let _c0 = env.emit_c0(&mut b, 83010);
        let r = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(8202),
                    link_name: s_use_ref_u32,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            REF_TY,
            O,
        );
        let b_a = b.block();
        let b_b = b.block();
        let b_join = b.block();
        let s_phi = b.block_param(b_join, SLOT_ENUM, O);
        b.terminate(
            e,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(b_a),
                }],
                default: BlockTarget::bare(b_b),
            },
        );
        let slot_a = b.op(
            b_a,
            OpKind::Aggregate {
                ty: SLOT_ENUM,
                variant: 0,
                active_field: None,
                fields: vec![r],
            },
            SLOT_ENUM,
            O,
        );
        b.terminate(b_a, RTerm::Goto(BlockTarget::new(b_join, vec![slot_a])));
        let slot_b = b.op(
            b_b,
            OpKind::Aggregate {
                ty: SLOT_ENUM,
                variant: 1,
                active_field: None,
                fields: vec![n],
            },
            SLOT_ENUM,
            O,
        );
        b.terminate(b_b, RTerm::Goto(BlockTarget::new(b_join, vec![slot_b])));

        let r_unpacked = b.op(
            b_join,
            OpKind::Field {
                base: s_phi,
                variant: Some(0),
                field: 0,
            },
            REF_TY,
            O,
        );
        let r_raw = b.op(
            b_join,
            OpKind::Field {
                base: r_unpacked,
                variant: None,
                field: 0,
            },
            JS_VAL,
            O,
        );
        let hb = b.op(
            b_join,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(8204),
                    link_name: s_hb_from_val,
                },
                args: vec![r_raw],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            HOST_BOX_TY,
            O,
        );
        let clos = b.op(
            b_join,
            OpKind::Aggregate {
                ty: READ_CLOS,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            READ_CLOS,
            O,
        );
        let read_v = b.op(
            b_join,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(83011),
                    link_name: s_boxref,
                },
                args: vec![hb, clos],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_boxref,
                    def: synthetic_def(83011),
                    helpers: Vec::new(),
                }),
            },
            U32,
            O,
        );
        let k_children = b.op(
            b_join,
            OpKind::Const(ConstTree::Str(env.s_children)),
            env.ref_str,
            O,
        );
        let props = b.op(
            b_join,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(83012),
                    link_name: env.s_objlit,
                },
                args: vec![k_children, read_v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: env.s_objlit,
                    def: synthetic_def(83012),
                    helpers: Vec::new(),
                }),
            },
            JS_VAL,
            O,
        );
        let div = b.op(
            b_join,
            OpKind::Const(ConstTree::Str(env.s_div)),
            env.ref_str,
            O,
        );
        let el = b.op(
            b_join,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(83013),
                    link_name: env.s_jsx,
                },
                args: vec![div, props],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(env.jsx_bytes)),
            },
            JS_VAL,
            O,
        );
        b.terminate(b_join, RTerm::Return(Some(el)));
        add_fn(
            "comp_ref_enum",
            item_id,
            b.finish(),
            &["use_ref_u32", "host_box_from_value", "read_u32_clos"],
        );
    }

    // 2. `hook_ref_map` (`RefMap`/`RefHashMap` pattern in `release-fast`): opaque call returning
    //    `Ref<u32>` -> `host_box_from_value` -> uninlined `host_box_with_ref` in a custom hook.
    {
        let item_id = HostMutTestEnv::item_id(8302);
        let mut b = FuncBuilder::new(item_id, HostMutTestEnv::sig(vec![U32], U32));
        let k = b.param(U32, O);
        let _st = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(8203),
                    link_name: s_use_state_u32,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            STATE_TY,
            O,
        );
        let r_opaque = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(83021),
                    link_name: s_map_get,
                },
                args: vec![k],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(map_get_bytes)),
            },
            REF_TY,
            O,
        );
        let r_raw = b.op(
            e,
            OpKind::Field {
                base: r_opaque,
                variant: None,
                field: 0,
            },
            JS_VAL,
            O,
        );
        let hb = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(8204),
                    link_name: s_hb_from_val,
                },
                args: vec![r_raw],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            HOST_BOX_TY,
            O,
        );
        let hb_cell = b.cell(HOST_BOX_TY, false, O);
        b.effect(e, OpKind::CellAlloc(hb_cell), O);
        b.effect(
            e,
            OpKind::CellStore {
                cell: hb_cell,
                v: hb,
            },
            O,
        );
        let hb_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(hb_cell),
                path: Vec::new(),
                mutable: false,
            },
            REF_HOST_BOX_TY,
            O,
        );
        let out = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(8205),
                    link_name: s_hb_with_ref,
                },
                args: vec![hb_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            O,
        );
        b.terminate(e, RTerm::Return(Some(out)));
        add_fn(
            "hook_ref_map",
            item_id,
            b.finish(),
            &["use_state_u32", "host_box_from_value", "host_box_with_ref"],
        );
    }

    // 3. `hook_box_tls` (`BoxTls` pattern in `release-fast`): opaque call returning `HostBox<u32>`
    //    -> direct `BoxRef` in a custom hook.
    {
        let item_id = HostMutTestEnv::item_id(8303);
        let mut b = FuncBuilder::new(item_id, HostMutTestEnv::sig(Vec::new(), U32));
        let _st = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(8203),
                    link_name: s_use_state_u32,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            STATE_TY,
            O,
        );
        let hb_tls = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(83031),
                    link_name: s_tls_get,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(tls_get_bytes)),
            },
            HOST_BOX_TY,
            O,
        );
        let clos = b.op(
            e,
            OpKind::Aggregate {
                ty: READ_CLOS,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            READ_CLOS,
            O,
        );
        let out = HostMutTestEnv::marker(&mut b, 83032, s_boxref, vec![hb_tls, clos], U32);
        b.terminate(e, RTerm::Return(Some(out)));
        add_fn(
            "hook_box_tls",
            item_id,
            b.finish(),
            &["use_state_u32", "read_u32_clos"],
        );
    }

    // 4. Positive control: `comp_state_with_positive` in the SAME program (where `HostBox` IS
    //    mutated!) converts `State<u32>` -> `HostBox<u32>` via `host_box_from_value` and reads
    //    via `BoxRef` -> MUST STILL MEMOIZE!
    {
        let item_id = HostMutTestEnv::item_id(8304);
        let mut b = FuncBuilder::new(item_id, HostMutTestEnv::sig(Vec::new(), JS_VAL));
        let _c0 = env.emit_c0(&mut b, 83040);
        let st = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(8203),
                    link_name: s_use_state_u32,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            STATE_TY,
            O,
        );
        let st_raw = b.op(
            e,
            OpKind::Field {
                base: st,
                variant: None,
                field: 0,
            },
            JS_VAL,
            O,
        );
        let hb = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: HostMutTestEnv::item_id(8204),
                    link_name: s_hb_from_val,
                },
                args: vec![st_raw],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            HOST_BOX_TY,
            O,
        );
        let clos = b.op(
            e,
            OpKind::Aggregate {
                ty: READ_CLOS,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            READ_CLOS,
            O,
        );
        let read_v = HostMutTestEnv::marker(&mut b, 83041, s_boxref, vec![hb, clos], U32);
        let k_children = env.const_str(&mut b, env.s_children);
        let props = HostMutTestEnv::marker(
            &mut b,
            83042,
            env.s_objlit,
            vec![k_children, read_v],
            JS_VAL,
        );
        let div = env.const_str(&mut b, env.s_div);
        let el = HostMutTestEnv::ext(&mut b, 83043, env.s_jsx, env.jsx_bytes, vec![div, props]);
        b.terminate(e, RTerm::Return(Some(el)));
        add_fn(
            "comp_state_with_positive",
            item_id,
            b.finish(),
            &["use_state_u32", "host_box_from_value", "read_u32_clos"],
        );
    }

    let heap = HeapPlan::default();
    let _outcome = super::run(&mut table, &mut funcs, &live, &items, &heap);

    // Check `comp_ref_enum`: `BoxRef` must NOT be gated by a memo cache check (must stay in the
    // join block, not inside a miss block guarded by StrictEq on the enum-extracted Ref).
    {
        let jn = JsName::from("comp_ref_enum");
        let out_fn = funcs[&jn].as_ref().unwrap();
        let out_ins = table[&jn].jir.interns().unwrap();
        out_fn
            .verify(&out_ins.types)
            .expect("comp_ref_enum verifies");
        let doms = Dominators::of(out_fn);
        let boxref_bb = out_fn
            .blocks
            .iter_enumerated()
            .find_map(|(bi, blk)| {
                blk.all_ops()
                    .any(|op| call_host_intrinsic(op, out_ins) == Some(HostIntrinsic::BoxRef))
                    .then_some(bi)
            })
            .expect("comp_ref_enum retains BoxRef");
        let jsx_bb = out_fn
            .blocks
            .iter_enumerated()
            .find_map(|(bi, blk)| {
                blk.all_ops()
                    .any(|op| is_jsx_element_creation_call(op, out_ins))
                    .then_some(bi)
            })
            .expect("comp_ref_enum retains jsx");
        assert!(
            doms.dominates(boxref_bb, jsx_bb),
            "RefEnum BoxRef MUST dominate jsx unconditionally (never inside a memo cache miss branch)"
        );
    }

    // Check `hook_ref_map` and `hook_box_tls`: custom-hook pass MUST NOT synthesize `c(N)`.
    for hook_name in ["hook_ref_map", "hook_box_tls"] {
        let jn = JsName::from(hook_name);
        let out_fn = funcs[&jn].as_ref().unwrap();
        let out_ins = table[&jn].jir.interns().unwrap();
        out_fn
            .verify(&out_ins.types)
            .unwrap_or_else(|err| panic!("{hook_name} verifies: {err:?}"));
        assert_eq!(
            HostMutTestEnv::cache_size_in(out_fn, out_ins),
            None,
            "{hook_name}: opaque Ref / HostBox read MUST NOT be memoized by custom_hooks"
        );
    }

    // Check `comp_state_with_positive`: `State<u32>` -> `HostBox<u32>` `BoxRef` MUST still cache!
    {
        let jn = JsName::from("comp_state_with_positive");
        let out_fn = funcs[&jn].as_ref().unwrap();
        let out_ins = table[&jn].jir.interns().unwrap();
        out_fn
            .verify(&out_ins.types)
            .expect("comp_state_with_positive verifies");
        let boxref_in_entry = out_fn.blocks[RBlockId(0)]
            .all_ops()
            .any(|op| call_host_intrinsic(op, out_ins) == Some(HostIntrinsic::BoxRef));
        assert!(
            !boxref_in_entry,
            "State<u32> BoxRef MUST still be memoized inside a cache miss block even when HostBox is mutated elsewhere"
        );
    }
}
