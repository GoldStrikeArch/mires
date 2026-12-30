#![allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-function flat-ABI fixtures inline"
)]

use std::collections::{BTreeMap, BTreeSet};

use crate::analysis::param_use::{ParamUse, WriteAccess, WrittenFields};
use crate::analysis::refs::{self, RefScan};
use crate::item::{ItemKind, ItemMap, JsName, LinkItem, Linkage};
use crate::jir::decline::{BoundaryDecline, Decline};
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{
    BlockTarget, CallLikeThrowingOpKind, CellId, Func, Op, OpKind, RBlock, RBlockId, RCallee,
    RTerm, Root, SwitchCase, ValueId,
};
use crate::jir::semantic::{BodySemantic, ConstTree, InlineHint, ItemId, TypeId};
use crate::jir::summary::ItemClass;
use crate::jir::types::{
    AdtKind, DropKind, EnumMeta, EnumTagLayout, FieldIdx, HeapAllocator, IntWidth, JsShape,
    NominalAbi, PinnedBoundary, PointerForm, SpecializedEnumRepr, StructBoundaryKind,
    StructCandidate, StructMeta, TypeKind, TypeTable, VariantIdx, WireEnumRepr,
};
use crate::opts::Opts;
use mires_object::index_vec::IndexVec;

use super::plan::{
    allocate_spill_names, close_over_forwards, field_only_value, refuses, result_forwards_survive,
    tagged_chain_members, terminal_reason, Candidate, ResultForwardInfo,
};
use super::rewrite::{rewrite_callee_with, unbox_scalar_ref_cells};
use super::shapes::{
    flat_param, flat_param_with, flat_result, product_node, recursive_shape, scalar_leaf_result,
    shapes_agree, store_view_ty,
};
use super::*;
use crate::jir::interns::StrId;
use crate::jir::repr::{FuncBuilder, Proj};
use crate::jir::semantic::{
    AbiSignature, CastKind, DefinitionId, DirectItemRef, DropGlueLoop, GlobalReference,
    HostPayload, LocalId, Signature, SpreadArgument, StaticRef,
};
use crate::jir::types::{FieldDescriptor, FieldKey, JsFacts, LayoutFacts, TypeDescriptor};
use crate::jir::{Interns, OriginId};

const U32: TypeId = TypeId(1);
const PAIR: TypeId = TypeId(2);
const REF_PAIR: TypeId = TypeId(3);
const UNIT: TypeId = TypeId(4);
const FN_DEF: TypeId = TypeId(5);
/// `Result<u32, u32>`: two variants, so its fields depend on the value.
const RESULT: TypeId = TypeId(6);
/// `(u32, ())`: one field that says nothing.
const CTX: TypeId = TypeId(7);
const REF_U32: TypeId = TypeId(8);
const NO_ORIGIN: OriginId = OriginId(0);

fn item(local_hash: u64) -> ItemId {
    ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash,
        },
        instantiation: u128::from(local_hash),
    }
}

fn descriptor(id: TypeId, kind: TypeKind) -> TypeDescriptor {
    let zst = id == UNIT || id == FN_DEF;
    let aggregate = matches!(id, PAIR | RESULT | CTX);
    let shape = match id {
        RESULT => JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
        PAIR => JsShape::PositionalFields(IndexVec::from(
            (0..2)
                .map(|index| FieldDescriptor {
                    key: FieldKey::Index(index),
                    ty: U32,
                    offset: u64::from(index) * 4,
                })
                .collect::<Vec<_>>(),
        )),
        CTX => JsShape::PositionalFields(IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: U32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: UNIT,
                offset: 4,
            },
        ])),
        _ => JsShape::Plain,
    };
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(
            if zst { 0 } else { 8 },
            std::num::NonZeroU64::new(if zst { 1 } else { 4 }).unwrap(),
        ),
        js: JsFacts {
            is_indirect: aggregate,
            needs_clone: aggregate,
            shape,
            ..JsFacts::plain(id)
        },
    }
}

/// `u32`, `(u32, u32)`, `&mut (u32, u32)`, `()`, and a `fn` item resolving to item 9.
fn interns() -> Interns {
    let mut interns = Interns::new();
    for descriptor in [
        descriptor(
            U32,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
        ),
        descriptor(PAIR, TypeKind::Tuple(vec![U32, U32])),
        descriptor(
            REF_PAIR,
            TypeKind::Reference {
                pointee: PAIR,
                mutable: true,
            },
        ),
        descriptor(UNIT, TypeKind::Tuple(Vec::new())),
        descriptor(CTX, TypeKind::Tuple(vec![U32, UNIT])),
        descriptor(
            REF_U32,
            TypeKind::Reference {
                pointee: U32,
                mutable: true,
            },
        ),
        {
            let variant = |name: u32, ok: bool| crate::jir::types::VariantDescriptor {
                name: StrId(name),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: U32,
                    offset: 4,
                }]),
                logical_discr: i128::from(ok),
            };
            descriptor(
                RESULT,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 7,
                    },
                    args: vec![U32, U32],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![variant(0, true), variant(0, false)]),
                        tag_layout: EnumTagLayout::None,
                        result_ok_variant: Some(VariantIdx(0)),
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
            )
        },
        descriptor(
            FN_DEF,
            TypeKind::FnDef {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 9,
                },
                sig: crate::jir::interns::SigId(0),
                instance: Some(DirectItemRef {
                    item: item(9),
                    link_name: StrId(0),
                }),
            },
        ),
    ] {
        interns.types.insert(descriptor);
    }
    interns
}

fn signature(arguments: Vec<TypeId>, result: TypeId) -> Signature {
    let parameters = arguments.len() as u16;
    Signature {
        arguments,
        result,
        abi: AbiSignature {
            parameters,
            spread: None,
            caller_location: false,
            inline: InlineHint::None,
        },
    }
}

/// `fn step(p: &mut (u32, u32)) { let d = *p; d.1 = d.0; }`
fn callee() -> Func {
    let mut builder = FuncBuilder::new(item(1), signature(vec![REF_PAIR], UNIT));
    let p = builder.param(REF_PAIR, NO_ORIGIN);
    let d = builder.op(FuncBuilder::ENTRY, OpKind::Deref(p), PAIR, NO_ORIGIN);
    let high = builder.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: d,
            variant: None,
            field: 0,
        },
        U32,
        NO_ORIGIN,
    );
    builder.effect(
        FuncBuilder::ENTRY,
        OpKind::SetField {
            base: d,
            variant: None,
            field: 1,
            v: high,
        },
        NO_ORIGIN,
    );
    builder.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    builder.finish()
}

/// `fn caller(x: u32) -> u32 { let mut p = (x, x); step(&mut p); p.0 }`
fn caller() -> Func {
    let mut builder = FuncBuilder::new(item(2), signature(vec![U32], U32));
    let x = builder.param(U32, NO_ORIGIN);
    let pair = builder.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: PAIR,
            variant: 0,
            active_field: None,
            fields: vec![x, x],
        },
        PAIR,
        NO_ORIGIN,
    );
    let view = builder.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(pair),
            path: Vec::new(),
            mutable: true,
        },
        REF_PAIR,
        NO_ORIGIN,
    );
    builder.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(1),
                link_name: StrId(0),
            },
            args: vec![view],
            track_caller: CallerLocation::None,
            semantic: crate::jir::semantic::CallSemantic::Ordinary,
        },
        NO_ORIGIN,
    );
    let low = builder.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: pair,
            variant: None,
            field: 0,
        },
        U32,
        NO_ORIGIN,
    );
    builder.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(low)));
    builder.finish()
}

/// `fn make_pair(x: u32) -> Pair { Pair(x, x) }`
fn result_callee() -> Func {
    let mut builder = FuncBuilder::new(item(3), signature(vec![U32], PAIR));
    let x = builder.param(U32, NO_ORIGIN);
    let pair = builder.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: PAIR,
            variant: 0,
            active_field: None,
            fields: vec![x, x],
        },
        PAIR,
        NO_ORIGIN,
    );
    builder.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(pair)));
    builder.finish()
}

/// `fn use_pair(x: u32) -> u32 { make_pair(x).0 }`
fn result_caller() -> Func {
    let mut builder = FuncBuilder::new(item(4), signature(vec![U32], U32));
    let x = builder.param(U32, NO_ORIGIN);
    let pair = builder.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(3),
                link_name: StrId(0),
            },
            args: vec![x],
            track_caller: CallerLocation::None,
            semantic: crate::jir::semantic::CallSemantic::Ordinary,
        },
        PAIR,
        NO_ORIGIN,
    );
    let left = builder.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: pair,
            variant: None,
            field: 0,
        },
        U32,
        NO_ORIGIN,
    );
    builder.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(left)));
    builder.finish()
}

/// `fn forward_pair(x: u32) -> u32 { consume_pair(make_pair(x)) }`
fn forwarding_result_caller() -> Func {
    let mut builder = FuncBuilder::new(item(4), signature(vec![U32], U32));
    let x = builder.param(U32, NO_ORIGIN);
    let pair = builder.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(3),
                link_name: StrId(0),
            },
            args: vec![x],
            track_caller: CallerLocation::None,
            semantic: crate::jir::semantic::CallSemantic::Ordinary,
        },
        PAIR,
        NO_ORIGIN,
    );
    let consumed = builder.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(5),
                link_name: StrId(0),
            },
            args: vec![pair],
            track_caller: CallerLocation::None,
            semantic: crate::jir::semantic::CallSemantic::Ordinary,
        },
        U32,
        NO_ORIGIN,
    );
    builder.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(consumed)));
    builder.finish()
}

fn flat_pair() -> FlatParam {
    FlatParam::aggregate(
        PAIR,
        vec![U32, U32],
        vec![0, 1],
        ParamAccess::MutRef { written_mask: 0b11 },
    )
}

fn flat_sig() -> FlatSig {
    FlatSig {
        params: vec![Some(flat_pair())],
        result: None,
        spill: 1,
        returns_out_field: true,
    }
}

#[test]
fn slice_positions_account_for_earlier_product_expansion() {
    let slice = FlatParam::slice(REF_PAIR, vec![REF_PAIR, U32, U32]);
    let sig = FlatSig {
        params: vec![Some(flat_pair()), Some(slice), None],
        result: None,
        spill: 0,
        returns_out_field: false,
    };
    assert_eq!(sig.slice_jir_positions(), vec![2]);
}

#[test]
fn a_private_clone_inherits_its_sources_direct_call_retargets() {
    let source = JsName::new("source".to_owned());
    let clone = JsName::new("source$n1".to_owned());
    let target = JsName::new("target$n1".to_owned());
    let mut planned = PlannedAbi::default();
    planned.register_clone_bstr(
        item(1),
        &source,
        clone.clone(),
        item(10),
        FlatSig::default(),
    );
    planned.add_site_retarget(source, RBlockId(0), 0, item(2), target.clone());
    planned.inherit_clone_retargets();
    let mut pool = crate::plan::names::NamePool::from_table(&BTreeMap::new());
    let plan = planned.finalize_generated_names(&mut pool);

    assert_eq!(plan.call_retargets(&clone).get(&item(2)), Some(&target));
    assert_eq!(
        plan.site_retargets
            .get(&clone)
            .and_then(|sites| sites.get(&(RBlockId(0), 0))),
        Some(&item(2)),
        "private clone must inherit per-site retargets from its canonical source"
    );
    assert!(
        plan.callers
            .get(&item(2))
            .is_some_and(|callers| callers.contains(&clone)),
        "inherited per-site retarget must register the clone in `callers`"
    );
}

#[test]
fn economic_groups_couple_shared_callers_and_subset_the_executable_plan() {
    let one = JsName::new("one".to_owned());
    let two = JsName::new("two".to_owned());
    let three = JsName::new("three".to_owned());
    let shared = JsName::new("shared".to_owned());
    let separate = JsName::new("separate".to_owned());
    let mut plan = AbiPlan::default();
    for (id, name) in [
        (item(1), one.clone()),
        (item(2), two),
        (item(3), three.clone()),
    ] {
        plan.flat.insert(id, FlatSig::default());
        plan.names.insert(id, name.clone());
        plan.select(&name, &FlatSig::default());
    }
    plan.callers
        .insert(item(1), BTreeSet::from([shared.clone()]));
    plan.callers.insert(item(2), BTreeSet::from([shared]));
    plan.callers.insert(item(3), BTreeSet::from([separate]));

    assert_eq!(
        plan.economic_groups(),
        vec![
            BTreeSet::from([item(1), item(2)]),
            BTreeSet::from([item(3)])
        ]
    );
    let subset = plan.subset(&BTreeSet::from([item(1), item(2)]));
    assert_eq!(
        subset.flat.keys().copied().collect::<Vec<_>>(),
        vec![item(1), item(2)]
    );
    assert_eq!(subset.source_name(item(1)), Some(&one));
    assert!(!subset.touches(&three));
}

#[test]
fn economic_groups_close_transitively_across_a_later_bridge() {
    let mut plan = AbiPlan::default();
    for (id, name) in [(item(1), "one"), (item(2), "two"), (item(3), "three")] {
        let name = JsName::new(name.to_owned());
        plan.flat.insert(id, FlatSig::default());
        plan.names.insert(id, name.clone());
        plan.select(&name, &FlatSig::default());
    }
    let ac = JsName::new("ac".to_owned());
    let bc = JsName::new("bc".to_owned());
    plan.callers.insert(item(1), BTreeSet::from([ac.clone()]));
    plan.callers.insert(item(2), BTreeSet::from([bc.clone()]));
    plan.callers.insert(item(3), BTreeSet::from([ac, bc]));

    assert_eq!(
        plan.economic_groups(),
        vec![BTreeSet::from([item(1), item(2), item(3)])]
    );
}

fn flat_result_sig() -> FlatSig {
    FlatSig {
        params: vec![None],
        result: Some(flat_result(&interns().types, PAIR).expect("a pair result")),
        spill: 1,
        returns_out_field: false,
    }
}

fn link_item(name: &str, refs: &[&str]) -> LinkItem {
    LinkItem {
        name: JsName::new(name.to_owned()),
        kind: ItemKind::Fn,
        js: String::new(),
        refs: refs.iter().map(|r| JsName::new((*r).to_owned())).collect(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: String::new(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    }
}

fn ineligible_of(op: OpKind) -> BTreeSet<ItemId> {
    let interns = interns();
    let mut scan = RefScan::default();
    refs::scan_op(
        &callee(),
        &Op {
            result: None,
            origin: NO_ORIGIN,
            kind: op,
        },
        Some(&interns.types),
        &mut scan,
    );
    scan.ineligible()
}

#[test]
fn a_reference_to_an_aggregate_is_a_flat_parameter_and_a_scalar_is_not() {
    let interns = interns();
    let flat = flat_param(&interns.types, REF_PAIR, true).expect("a reference to a tuple");
    assert_eq!(
        flat.kind,
        FlatParamKind::Aggregate {
            field_tys: vec![U32, U32],
            passed: vec![0, 1],
            access: ParamAccess::MutRef { written_mask: 0b11 },
        }
    );
    assert!(flat.by_ref() && flat.mutable() && flat.written());
    assert_eq!(
        flat_param(&interns.types, PAIR, true).map(|flat| flat.by_ref()),
        Some(false)
    );
    assert_eq!(flat_param(&interns.types, U32, true), None);
}

#[test]
fn an_exported_callee_is_refused() {
    assert_eq!(
        refuses(
            Some(&Linkage::exported("step".into())),
            None,
            &callee(),
            false,
            &BTreeSet::new()
        ),
        Some(BoundaryDecline::Exported)
    );
}

#[test]
fn a_spread_or_track_caller_abi_is_refused() {
    let mut spread = callee();
    spread.sig.abi.spread = Some(SpreadArgument {
        local: LocalId(1),
        arity: 2,
    });
    assert_eq!(
        refuses(
            Some(&Linkage::internal()),
            None,
            &spread,
            false,
            &BTreeSet::new()
        ),
        Some(BoundaryDecline::SpreadAbi)
    );
    let mut tracked = callee();
    tracked.sig.abi.caller_location = true;
    assert_eq!(
        refuses(
            Some(&Linkage::internal()),
            None,
            &tracked,
            false,
            &BTreeSet::new()
        ),
        Some(BoundaryDecline::SpreadAbi)
    );
}

#[test]
fn a_chunked_program_refuses_the_whole_plan() {
    assert_eq!(
        refuses(
            Some(&Linkage::internal()),
            None,
            &callee(),
            true,
            &BTreeSet::new()
        ),
        Some(BoundaryDecline::Chunks)
    );
}

#[test]
fn drop_glue_is_refused_because_host_lowerings_name_it_by_type() {
    assert_eq!(
        refuses(
            Some(&Linkage::internal()),
            Some(BodySemantic::DropGlue {
                ty: PAIR,
                loop_bound: DropGlueLoop::General,
            }),
            &callee(),
            false,
            &BTreeSet::new()
        ),
        Some(BoundaryDecline::NonCallReference)
    );
}

#[test]
fn an_item_named_outside_a_direct_call_is_refused() {
    let ineligible = BTreeSet::from([item(1)]);
    assert_eq!(
        refuses(
            Some(&Linkage::internal()),
            None,
            &callee(),
            false,
            &ineligible
        ),
        Some(BoundaryDecline::NonCallReference)
    );
    assert_eq!(
        refuses(
            Some(&Linkage::internal()),
            None,
            &callee(),
            false,
            &BTreeSet::new()
        ),
        None
    );
}

#[test]
fn a_vtable_entry_keeps_its_item_out_of_the_plan() {
    // A vtable has no `Func`, so it is never in `funcs`: its `refs` name the method.
    let table = BTreeMap::from([
        (JsName::new("vt".to_owned()), link_item("vt", &["step"])),
        (JsName::new("step".to_owned()), link_item("step", &[])),
    ]);
    let funcs = BTreeMap::from([(JsName::new("step".to_owned()), Ok(callee()))]);
    let by_name = BTreeMap::from([("step", item(1))]);
    assert_eq!(
        refs::named_by_unlowered(&table, &funcs, &by_name),
        BTreeSet::from([item(1)])
    );
}

#[test]
fn a_function_constant_names_its_item() {
    assert_eq!(
        ineligible_of(OpKind::Const(ConstTree::Aggregate(vec![
            ConstTree::Global {
                target: GlobalReference::Function(DirectItemRef {
                    item: item(9),
                    link_name: StrId(0),
                }),
                offset: 0,
            }
        ]))),
        BTreeSet::from([item(9)])
    );
}

#[test]
fn a_reified_function_pointer_names_its_item() {
    assert_eq!(
        ineligible_of(OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: ValueId(0),
            from: FN_DEF,
            to: U32,
        }),
        BTreeSet::from([item(9)])
    );
}

#[test]
fn an_intrinsic_fallback_names_its_item() {
    assert_eq!(
        ineligible_of(OpKind::Intrinsic {
            name: StrId(0),
            types: Vec::new(),
            fallback: Some(DirectItemRef {
                item: item(9),
                link_name: StrId(0),
            }),
            args: Vec::new(),
            track_caller: CallerLocation::None,
        }),
        BTreeSet::from([item(9)])
    );
}

#[test]
fn a_host_call_names_its_callee_and_its_helpers() {
    assert_eq!(
        ineligible_of(OpKind::Call {
            callee: RCallee::Direct {
                item: item(1),
                link_name: StrId(0),
            },
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: crate::jir::semantic::CallSemantic::Host(HostPayload::Marker {
                section: StrId(0),
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 0,
                },
                helpers: vec![(
                    StrId(0),
                    DirectItemRef {
                        item: item(9),
                        link_name: StrId(0),
                    },
                )],
            }),
        }),
        BTreeSet::from([item(1), item(9)])
    );
}

#[test]
fn a_host_call_names_the_body_of_a_closure_argument() {
    // `lower/js/host.rs::closure_item` resolves the thunk from the argument's own type.
    let interns = interns();
    let mut scan = RefScan::default();
    let mut builder = FuncBuilder::new(item(2), signature(vec![FN_DEF], UNIT));
    let closure = builder.param(FN_DEF, NO_ORIGIN);
    let func = builder.finish();
    refs::scan_op(
        &func,
        &Op {
            result: None,
            origin: NO_ORIGIN,
            kind: OpKind::Call {
                callee: RCallee::Runtime {
                    member: StrId(0),
                    sysroot: true,
                },
                args: vec![closure],
                track_caller: CallerLocation::None,
                semantic: crate::jir::semantic::CallSemantic::Host(HostPayload::Map {
                    marker: StrId(0),
                }),
            },
        },
        Some(&interns.types),
        &mut scan,
    );
    let ineligible = scan.ineligible();
    // The body named by the type's own definition and instantiation, and the item the `FnDef`
    // resolves to.
    assert!(ineligible.contains(&ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: 9,
        },
        instantiation: FN_DEF.0,
    }));
    assert!(ineligible.contains(&item(9)));
}

#[test]
fn a_plain_direct_call_names_nothing() {
    assert!(ineligible_of(OpKind::Call {
        callee: RCallee::Direct {
            item: item(1),
            link_name: StrId(0),
        },
        args: Vec::new(),
        track_caller: CallerLocation::None,
        semantic: crate::jir::semantic::CallSemantic::Ordinary,
    })
    .is_empty());
}

#[test]
fn every_compiler_decline_maps_to_a_physical_terminal_reason() {
    for decline in Decline::catalog() {
        let reason = terminal_reason(decline.code());
        assert!(
            [
                "not-considered.",
                "legality.",
                "boundary.",
                "cost.",
                "lower.",
                "validation.",
            ]
            .iter()
            .any(|prefix| reason.starts_with(prefix)),
            "{} mapped to {reason}",
            decline.code()
        );
    }
    assert_eq!(
        terminal_reason("encode.constant-unreadable"),
        "lower.encode.constant-unreadable"
    );
    assert_eq!(
        terminal_reason("merge.summary-conflict"),
        "validation.merge.summary-conflict"
    );
}

#[test]
fn the_callee_rewrite_takes_fields_and_returns_out_fields() {
    let interns = interns();
    let mut func = callee();
    func.verify(&interns.types).expect("the fixture verifies");
    rewrite_callee(&mut func, &flat_sig());
    func.verify(&interns.types)
        .expect("the rewritten callee verifies");
    assert_eq!(func.params().len(), 2);
    assert_eq!(func.sig.abi.parameters, 2);
    assert_eq!(func.sig.result, U32);
    assert_eq!(func.sig.arguments, vec![U32, U32]);
    assert!(matches!(
        func.blocks[RBlockId(0)].plain_ops[0].kind,
        OpKind::Aggregate { ty: PAIR, .. }
    ));
    assert!(matches!(
        func.blocks[RBlockId(0)].plain_ops[1].kind,
        OpKind::BorrowView { .. }
    ));
    let spills = func.blocks[RBlockId(0)]
        .all_ops()
        .filter(|op| matches!(op.kind, OpKind::SpillWrite { index, .. } if index.get() == 1))
        .count();
    assert_eq!(spills, 1);
    assert!(matches!(
        func.blocks[RBlockId(0)].term,
        RTerm::Return(Some(_))
    ));
}

#[test]
fn the_caller_rewrite_passes_fields_and_reads_the_spill_back() {
    let interns = interns();
    let mut plan = AbiPlan {
        spill_names: allocate_spill_names(1, &BTreeMap::new()).expect("spill name"),
        ..AbiPlan::default()
    };
    plan.flat.insert(item(1), flat_sig());
    let mut func = caller();
    func.verify(&interns.types).expect("the fixture verifies");
    rewrite_calls(&mut func, &plan, Some(&interns.types));
    func.verify(&interns.types)
        .expect("the rewritten caller verifies");
    let call = func.blocks[RBlockId(0)]
        .all_ops()
        .find(|op| matches!(op.kind, OpKind::Call { .. }))
        .expect("the call is still there");
    let OpKind::Call { args, .. } = &call.kind else {
        unreachable!()
    };
    assert_eq!(args.len(), 2);
    assert!(call.result.is_some());
    assert_eq!(
        func.blocks[RBlockId(0)]
            .all_ops()
            .filter(|op| matches!(op.kind, OpKind::SpillRead(slot) if slot.get() == 1))
            .count(),
        1
    );
    assert_eq!(
        func.blocks[RBlockId(0)]
            .all_ops()
            .filter(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
            .count(),
        2
    );
}

#[test]
fn the_callee_rewrite_returns_an_aggregate_as_lanes() {
    let interns = interns();
    let mut func = result_callee();
    func.verify(&interns.types).expect("the fixture verifies");
    rewrite_callee(&mut func, &flat_result_sig());
    func.verify(&interns.types)
        .expect("the rewritten result callee verifies");
    assert_eq!(func.sig.result, U32);
    assert!(matches!(
        func.blocks[RBlockId(0)].term,
        RTerm::Return(Some(_))
    ));
    assert_eq!(
        func.blocks[RBlockId(0)]
            .all_ops()
            .filter(|op| matches!(op.kind, OpKind::SpillWrite { index, .. } if index.get() == 1))
            .count(),
        1
    );
}

#[test]
fn the_caller_rewrite_rebuilds_a_flat_result_for_sroa() {
    let interns = interns();
    let mut plan = AbiPlan {
        spill_names: allocate_spill_names(1, &BTreeMap::new()).expect("spill name"),
        ..AbiPlan::default()
    };
    plan.flat.insert(item(3), flat_result_sig());
    let mut func = result_caller();
    let aggregate = func.blocks[RBlockId(0)].plain_ops[0]
        .result
        .expect("the original result");
    rewrite_calls(&mut func, &plan, Some(&interns.types));
    func.verify(&interns.types)
        .expect("the rewritten result caller verifies");
    let call = &func.blocks[RBlockId(0)].plain_ops[0];
    assert!(call.result.is_some_and(|value| value != aggregate));
    assert!(func.blocks[RBlockId(0)]
        .all_ops()
        .any(|op| matches!(op.kind, OpKind::SpillRead(slot) if slot.get() == 1)));
    assert!(func.blocks[RBlockId(0)].all_ops().any(|op| {
        op.result == Some(aggregate) && matches!(op.kind, OpKind::Aggregate { ty: PAIR, .. })
    }));
}

#[test]
fn only_field_consumers_admit_a_flat_result() {
    let result = flat_result(&interns().types, PAIR).expect("a pair result");
    let field_only = result_caller();
    let use_ =
        field_only_value(&field_only, ValueId(1), &result, &BTreeMap::new()).expect("field-only");
    assert!(use_.read && use_.forwards.is_empty());

    let mut returned_whole = result_caller();
    returned_whole.sig.result = PAIR;
    returned_whole.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(1)));
    assert!(field_only_value(&returned_whole, ValueId(1), &result, &BTreeMap::new()).is_none());
}

#[test]
fn a_result_may_forward_whole_only_into_a_selected_product_parameter() {
    let types = &interns().types;
    let result = flat_result(types, PAIR).expect("a pair result");
    let by_value = flat_param(types, PAIR, false).expect("a pair parameter");
    let potential = BTreeMap::from([(item(5), vec![Some(by_value)])]);
    let use_ = field_only_value(&forwarding_result_caller(), ValueId(1), &result, &potential)
        .expect("a compatible direct-call forward");
    assert!(!use_.read);
    assert_eq!(use_.forwards, BTreeSet::from([(item(5), 0)]));

    let selected = BTreeMap::from([(item(5), vec![true])]);
    assert!(result_forwards_survive(&use_.forwards, &selected));
    let declined = BTreeMap::from([(item(5), vec![false])]);
    assert!(!result_forwards_survive(&use_.forwards, &declined));
}

#[test]
fn a_spill_register_is_a_module_scope_let_the_walk_can_follow() {
    let plan = AbiPlan {
        spill_names: allocate_spill_names(2, &BTreeMap::new()).expect("two free names"),
        ..AbiPlan::default()
    };
    let items = plan.spill_items();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].name.as_str(), "$r1");
    assert_eq!(items[1].js, "\nlet $r2;\n");
    assert!(items[0].kind.is_binding());
}

/// The program may bind `$r1` itself — `#[unsafe(export_name = "$r1")]` is all it takes, and
/// a `link_dedup` winner keeps whichever name the program gave it. Overwriting the item with a
/// `let` would delete it, so the register steps aside instead.
#[test]
fn a_register_steps_past_a_name_the_program_already_uses() {
    let mut table = BTreeMap::new();
    table.insert(JsName::new("$r1".to_owned()), link_item("$r1", &[]));
    // Not defined by any item, only *mentioned* by one — an inline `js!` block naming a
    // global, say. A module-scope `let` of that name would capture the mention.
    table.insert(
        JsName::new("user".to_owned()),
        link_item("user", &["$r2", "$r1$1"]),
    );
    let names = allocate_spill_names(2, &table).expect("names are available");
    assert_eq!(
        names.iter().map(JsName::as_str).collect::<Vec<_>>(),
        ["$r1$2", "$r2$1"]
    );
    // A `$h`-shaped name is one `link::stub_missing` would synthesize a throwing body for, so
    // a register must never be spelled like one. None of the candidates can be.
    assert!(names.iter().all(|name| !name.as_str().contains("$h")));
}

/// The belt-and-braces path: nowhere left to put a register at all.
#[test]
fn a_register_with_no_name_left_refuses_the_plan() {
    let mut table = BTreeMap::new();
    for name in
        std::iter::once("$r1".to_owned()).chain((1..64).map(|suffix| format!("$r1${suffix}")))
    {
        table.insert(JsName::new(name.clone()), link_item(&name, &[]));
    }
    assert!(allocate_spill_names(1, &table).is_none());
    // Which is a decline of the whole plan, recorded per callee like any other.
    assert_eq!(
        Decline::Boundary(BoundaryDecline::GeneratedNameCollision).code(),
        "boundary.generated-name-collision"
    );
}

#[test]
fn the_sidecar_block_names_every_flat_and_declined_item() {
    let mut plan = AbiPlan {
        spill_names: allocate_spill_names(1, &BTreeMap::new()).expect("spill name"),
        ..AbiPlan::default()
    };
    plan.flat.insert(item(1), flat_sig());
    plan.names.insert(item(1), JsName::new("step".to_owned()));
    plan.declined.insert(
        JsName::new("keep".to_owned()),
        Decline::Boundary(BoundaryDecline::ParamEscapes),
    );
    assert_eq!(
        plan.json(true).expect("a plan was made"),
        "{\"applied\":true,\"registers\":1,\"flat\":[{\"item\":\"step\",\"params\":[2],\"result\":0,\"spill\":1,\"canonical_wrapper\":false}],\
         \"declined\":[{\"item\":\"keep\",\"reason\":\"boundary.param-escapes\"}]}"
    );
    assert!(AbiPlan::default().json(true).is_none());

    // Multi-partition merge: takes max registers, sorts flat & declined deterministically, and
    // drops any declined entry superseded by a surviving flat item.
    let mut plan_b = AbiPlan {
        spill_names: allocate_spill_names(3, &BTreeMap::new()).expect("spill names"),
        ..AbiPlan::default()
    };
    plan_b.flat.insert(item(2), flat_sig());
    plan_b
        .names
        .insert(item(2), JsName::new("alpha$n1".to_owned()));
    plan_b.clones.insert(
        JsName::new("alpha$n1".to_owned()),
        JsName::new("alpha".to_owned()),
    );
    plan_b.declined.insert(
        JsName::new("step".to_owned()),
        Decline::Boundary(BoundaryDecline::ParamEscapes),
    );
    plan_b.declined.insert(
        JsName::new("beta".to_owned()),
        Decline::Boundary(BoundaryDecline::ParamEscapes),
    );
    assert_eq!(
        AbiPlan::json_merged([&plan, &plan_b], true).expect("merged plan"),
        "{\"applied\":true,\"registers\":3,\"flat\":[\
         {\"item\":\"alpha$n1\",\"params\":[2],\"result\":0,\"spill\":1,\"canonical_wrapper\":true},\
         {\"item\":\"step\",\"params\":[2],\"result\":0,\"spill\":1,\"canonical_wrapper\":false}],\
         \"declined\":[\
         {\"item\":\"beta\",\"reason\":\"boundary.param-escapes\"},\
         {\"item\":\"keep\",\"reason\":\"boundary.param-escapes\"}]}"
    );
    assert!(AbiPlan::json_merged([&AbiPlan::default(), &AbiPlan::default()], true).is_none());
}

#[test]
fn a_small_enum_uses_the_common_tagged_product_shape() {
    let interns = interns();
    let param = flat_param(&interns.types, RESULT, true).expect("a tagged result parameter");
    assert_eq!(param.fields(), 2);
    assert_eq!(
        param.tagged().map(|shape| shape.fields.as_slice()),
        Some(&[(0, 0), (1, 0)][..])
    );
    let result = flat_result(&interns.types, RESULT).expect("a tagged result value");
    assert_eq!(result.fields(), 2);
    assert_eq!(result.tagged(), param.tagged());
    assert!(scalar_leaf_result(&interns.types, U32));
    assert!(!scalar_leaf_result(&interns.types, RESULT));
    // The zero-sized and the non-aggregate shapes have nothing to flatten either.
    assert_eq!(flat_param(&interns.types, UNIT, true), None);
    assert_eq!(flat_param(&interns.types, FN_DEF, true), None);
}

#[test]
fn a_zero_sized_field_is_rebuilt_rather_than_passed() {
    let interns = interns();
    let flat = flat_param(&interns.types, CTX, true).expect("a tuple with a unit field");
    assert_eq!(
        flat.kind,
        FlatParamKind::Aggregate {
            field_tys: vec![U32, UNIT],
            passed: vec![0],
            access: ParamAccess::ByValue,
        }
    );
    assert_eq!(flat.fields(), 1);
}

#[test]
fn an_unwritten_mutable_reference_needs_no_copy_back() {
    let interns = interns();
    let read_only = flat_param(&interns.types, REF_PAIR, false).expect("a reference");
    assert!(read_only.mutable() && !read_only.written());
    let sig = FlatSig {
        params: vec![Some(read_only)],
        result: None,
        spill: 0,
        returns_out_field: false,
    };
    assert!(sig.out_fields().is_empty());
    assert_eq!(flat_sig().out_fields(), vec![(0, 0), (0, 1)]);
}

#[test]
fn param_use_reports_whether_the_body_writes_through_the_reference() {
    use crate::analysis::param_use::{self, ParamKind};
    let interns = interns();
    let kinds = [Some(ParamKind::ByRef)];
    // `callee` writes `(*p).1`.
    let written = param_use::summarize(&callee(), &interns.types, &kinds);
    assert!(matches!(
        written[0],
        ParamUse::FieldOnly { access, .. } if access.is_written()
    ));
    // A body that only reads a field does not.
    let mut builder = FuncBuilder::new(item(3), signature(vec![REF_PAIR], U32));
    let p = builder.param(REF_PAIR, NO_ORIGIN);
    let d = builder.op(FuncBuilder::ENTRY, OpKind::Deref(p), PAIR, NO_ORIGIN);
    let high = builder.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: d,
            variant: None,
            field: 0,
        },
        U32,
        NO_ORIGIN,
    );
    builder.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(high)));
    let read = param_use::summarize(&builder.finish(), &interns.types, &kinds);
    assert!(matches!(
        read[0],
        ParamUse::FieldOnly {
            access: WriteAccess::ReadOnly,
            ..
        }
    ));
}

#[test]
fn a_tracked_caller_pins_its_callee_and_reports_its_own_reason() {
    // The reason is the plan's, and it is not the callee's own ABI that is at fault.
    assert_eq!(
        BoundaryDecline::TrackedCaller.code(),
        "boundary.tracked-caller"
    );
    let mut tracked = caller();
    tracked.sig.abi.caller_location = true;
    // The scan records the callee of every direct call a `#[track_caller]` body makes.
    let mut pinned = BTreeSet::new();
    for block in &tracked.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { item, .. },
                ..
            } = &op.kind
            {
                if tracked.sig.abi.caller_location {
                    pinned.insert(*item);
                }
            }
        }
    }
    assert_eq!(pinned, BTreeSet::from([item(1)]));
}

#[test]
fn a_caller_that_cannot_spell_the_fields_does_not_agree() {
    let interns = interns();
    let shapes = [Some(flat_pair())];
    assert!(shapes_agree(&interns.types, &shapes));
    // A table that does not know the aggregate at all cannot spell its fields.
    let mut other = crate::jir::types::TypeTable::new();
    other.insert(descriptor(
        U32,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
    ));
    assert!(!shapes_agree(&other, &shapes));
    // And one with no `&mut u32` still agrees: the field's own type stands in for the view.
    let mut no_reference = crate::jir::types::TypeTable::new();
    no_reference.insert(descriptor(
        U32,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
    ));
    no_reference.insert(descriptor(PAIR, TypeKind::Tuple(vec![U32, U32])));
    assert!(shapes_agree(&no_reference, &shapes));
    assert_eq!(store_view_ty(&interns.types, U32), Some(REF_U32));
    assert_eq!(store_view_ty(&no_reference, U32), Some(U32));
    assert_eq!(store_view_ty(&interns.types, REF_PAIR), None);
}

#[test]
fn a_parameter_forwarded_to_one_that_is_not_flat_is_not_flat_either() {
    let read_only = || {
        ParamUse::field_only(
            WriteAccess::ReadOnly,
            WrittenFields::All,
            BTreeSet::new(),
            BTreeSet::new(),
        )
    };
    let forwards = |to: ItemId| {
        ParamUse::field_only(
            WriteAccess::ForwardedOnly,
            WrittenFields::All,
            BTreeSet::new(),
            BTreeSet::from([(to, 0)]),
        )
    };
    let candidate = |name: &str, use_: ParamUse| Candidate {
        name: JsName::new(name.to_owned()),
        returns_zst: true,
        shapes: vec![Some(flat_pair())],
        result: None,
        result_forward: ResultForwardInfo::default(),
        tagged_leaf_consumer: false,
        uses: vec![use_],
        canonical: false,
    };
    // 3 -> 2 -> 1, and 1's parameter escapes: none of the three is flat.
    let candidates = BTreeMap::from([
        (item(1), candidate("one", ParamUse::Escapes)),
        (item(2), candidate("two", forwards(item(1)))),
        (item(3), candidate("three", forwards(item(2)))),
    ]);
    let flat = close_over_forwards(&candidates);
    assert_eq!(flat[&item(1)], vec![false]);
    assert_eq!(flat[&item(2)], vec![false]);
    assert_eq!(flat[&item(3)], vec![false]);
    // A forward to a parameter that stays flat keeps its caller flat.
    let candidates = BTreeMap::from([
        (item(1), candidate("one", read_only())),
        (item(2), candidate("two", forwards(item(1)))),
    ]);
    let flat = close_over_forwards(&candidates);
    assert_eq!(flat[&item(1)], vec![true]);
    assert_eq!(flat[&item(2)], vec![true]);
    // A forward to an item that is not a candidate at all is not flat.
    let candidates = BTreeMap::from([(item(2), candidate("two", forwards(item(9))))]);
    assert_eq!(close_over_forwards(&candidates)[&item(2)], vec![false]);
}

#[test]
fn tagged_admission_requires_a_result_forward_into_a_leaf_scalar_consumer() {
    let interns = interns();
    let param = flat_param(&interns.types, RESULT, false).expect("a tagged parameter");
    let result = flat_result(&interns.types, RESULT).expect("a tagged result");
    let read_only = || {
        ParamUse::field_only(
            WriteAccess::ReadOnly,
            WrittenFields::All,
            BTreeSet::new(),
            BTreeSet::new(),
        )
    };
    let candidate = |name: &str,
                     result: Option<FlatResult>,
                     forwards: BTreeSet<(ItemId, usize)>,
                     use_: ParamUse| {
        let forward_sites = if forwards.is_empty() { 0 } else { 2 };
        Candidate {
            name: JsName::new(name.to_owned()),
            returns_zst: false,
            shapes: vec![Some(param.clone())],
            result,
            result_forward: ResultForwardInfo {
                forwards,
                sites: forward_sites,
                hot: false,
            },
            tagged_leaf_consumer: name == "consumer",
            uses: vec![use_],
            canonical: false,
        }
    };
    let mut candidates = BTreeMap::from([
        (
            item(1),
            candidate(
                "producer",
                Some(result.clone()),
                BTreeSet::from([(item(2), 0)]),
                read_only(),
            ),
        ),
        (
            item(2),
            candidate(
                "middle",
                None,
                BTreeSet::new(),
                ParamUse::field_only(
                    WriteAccess::ForwardedOnly,
                    WrittenFields::All,
                    BTreeSet::new(),
                    BTreeSet::from([(item(3), 0)]),
                ),
            ),
        ),
        (
            item(3),
            candidate("consumer", None, BTreeSet::new(), read_only()),
        ),
        (
            item(4),
            candidate("isolated", Some(result), BTreeSet::new(), read_only()),
        ),
    ]);
    let mut cold_single = candidate(
        "cold_single",
        Some(flat_result(&interns.types, RESULT).expect("a tagged result")),
        BTreeSet::from([(item(3), 0)]),
        read_only(),
    );
    cold_single.result_forward.sites = 1;
    candidates.insert(item(5), cold_single);

    let chains = tagged_chain_members(&candidates);
    assert_eq!(chains.results, BTreeSet::from([item(1)]));
    assert_eq!(chains.params, BTreeSet::from([(item(2), 0), (item(3), 0)]));
    assert!(!chains.results.contains(&item(4)));
    assert!(!chains.results.contains(&item(5)));
    assert!(!chains.params.contains(&(item(4), 0)));
}

#[test]
fn a_retry_keeps_what_the_plan_refused() {
    let mut plan = AbiPlan {
        spill_names: allocate_spill_names(1, &BTreeMap::new()).expect("spill name"),
        ..AbiPlan::default()
    };
    plan.flat.insert(item(1), flat_sig());
    plan.names.insert(item(1), JsName::new("step".to_owned()));
    plan.touched.insert(JsName::new("step".to_owned()));
    plan.declined.insert(
        JsName::new("keep".to_owned()),
        Decline::Boundary(BoundaryDecline::ParamEscapes),
    );
    let emptied = plan.emptied();
    assert!(emptied.is_empty());
    assert!(!emptied.touches(&JsName::new("step".to_owned())));
    assert!(emptied.spill_items().is_empty());
    assert_eq!(
        emptied.json(true).expect("the refusals survive"),
        "{\"applied\":true,\"registers\":0,\"flat\":[],\"declined\":[{\"item\":\"keep\",\
         \"reason\":\"boundary.param-escapes\"}]}"
    );
}

#[test]
fn the_caller_stores_back_through_the_pointer_and_not_through_the_deref() {
    // Under JIR-R's value semantics a `Deref` yields a copy, so a `SetField` on it would not
    // reach the caller's storage; the interpreter is what says so.
    let interns = interns();
    let mut plan = AbiPlan {
        spill_names: allocate_spill_names(1, &BTreeMap::new()).expect("spill name"),
        ..AbiPlan::default()
    };
    plan.flat.insert(item(1), flat_sig());
    let mut func = caller();
    rewrite_calls(&mut func, &plan, Some(&interns.types));
    func.verify(&interns.types).expect("verifies");
    assert!(!func.blocks[RBlockId(0)]
        .all_ops()
        .any(|op| matches!(op.kind, OpKind::SetField { .. })));
    let stores = func.blocks[RBlockId(0)]
        .all_ops()
        .filter(|op| matches!(op.kind, OpKind::StoreThrough { .. }))
        .count();
    assert_eq!(stores, 2);
    assert!(func.blocks[RBlockId(0)].all_ops().any(|op| matches!(
        &op.kind,
        OpKind::BorrowView { path, .. }
            if matches!(path.as_slice(), [Proj::Deref, Proj::Field { field: 1, .. }])
    )));
}

#[test]
fn scalar_ref_and_mut_enum_rewrite_verify_and_unbox() {
    let mut interns = interns();
    let i32_ty = TypeId(100);
    let ref_i32_ty = TypeId(101);
    let state_ty = TypeId(102);
    let ref_state_ty = TypeId(103);
    let mut i32_desc = descriptor(
        i32_ty,
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W32,
        },
    );
    i32_desc.js.shape = JsShape::Int(crate::jir::types::IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    interns.types.insert(i32_desc);
    let mut ref_i32_desc = descriptor(
        ref_i32_ty,
        TypeKind::Reference {
            pointee: i32_ty,
            mutable: true,
        },
    );
    ref_i32_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(ref_i32_desc);
    let loading_name = interns.intern_str("Loading");
    let ready_name = interns.intern_str("Ready");
    let idle_name = interns.intern_str("Idle");
    let p_name = interns.intern_str("progress");
    let r_name = interns.intern_str("retries");
    let v_name = interns.intern_str("value");
    let mut state_desc = descriptor(
        state_ty,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 42,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    crate::jir::types::VariantDescriptor {
                        name: idle_name,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    crate::jir::types::VariantDescriptor {
                        name: loading_name,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(p_name),
                                ty: i32_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(r_name),
                                ty: i32_ty,
                                offset: 4,
                            },
                        ]),
                        logical_discr: 1,
                    },
                    crate::jir::types::VariantDescriptor {
                        name: ready_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(v_name),
                            ty: i32_ty,
                            offset: 0,
                        }]),
                        logical_discr: 2,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
    );
    state_desc.js.is_indirect = true;
    state_desc.js.needs_clone = true;
    state_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(state_desc);
    interns.types.insert(descriptor(
        ref_state_ty,
        TypeKind::Reference {
            pointee: state_ty,
            mutable: true,
        },
    ));

    let mut callee_b = FuncBuilder::new(
        item(10),
        signature(vec![ref_state_ty, i32_ty, ref_i32_ty], UNIT),
    );
    let p_state = callee_b.param(ref_state_ty, NO_ORIGIN);
    let p_i = callee_b.param(i32_ty, NO_ORIGIN);
    let p_acc = callee_b.param(ref_i32_ty, NO_ORIGIN);
    let cur_s = callee_b.op(
        FuncBuilder::ENTRY,
        OpKind::Deref(p_state),
        state_ty,
        NO_ORIGIN,
    );
    let d = callee_b.op(
        FuncBuilder::ENTRY,
        OpKind::Discriminant(cur_s),
        i32_ty,
        NO_ORIGIN,
    );
    let arm_idle = callee_b.block();
    let arm_loading = callee_b.block();
    let arm_ready = callee_b.block();
    let ret_block = callee_b.block();
    callee_b.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: d,
            scrut_ty: i32_ty,
            cases: vec![
                SwitchCase::bare(0, arm_idle),
                SwitchCase::bare(1, arm_loading),
            ],
            default: BlockTarget::bare(arm_ready),
        },
    );
    // Idle -> Ready { value: p_i }
    let agg0 = callee_b.op(
        arm_idle,
        OpKind::Aggregate {
            ty: state_ty,
            variant: 2,
            active_field: None,
            fields: vec![p_i],
        },
        state_ty,
        NO_ORIGIN,
    );
    callee_b.effect(
        arm_idle,
        OpKind::StoreThrough {
            ptr: p_state,
            v: agg0,
        },
        NO_ORIGIN,
    );
    callee_b.terminate(arm_idle, RTerm::Goto(BlockTarget::bare(ret_block)));

    // Loading -> Idle
    let agg1 = callee_b.op(
        arm_loading,
        OpKind::Aggregate {
            ty: state_ty,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        state_ty,
        NO_ORIGIN,
    );
    callee_b.effect(
        arm_loading,
        OpKind::StoreThrough {
            ptr: p_state,
            v: agg1,
        },
        NO_ORIGIN,
    );
    callee_b.terminate(arm_loading, RTerm::Goto(BlockTarget::bare(ret_block)));

    // Ready -> *acc += value; *state = Idle
    let s_r = callee_b.op(arm_ready, OpKind::Deref(p_state), state_ty, NO_ORIGIN);
    let f_val = callee_b.op(
        arm_ready,
        OpKind::Field {
            base: s_r,
            variant: Some(2),
            field: 0,
        },
        i32_ty,
        NO_ORIGIN,
    );
    let cur_acc = callee_b.op(arm_ready, OpKind::Deref(p_acc), i32_ty, NO_ORIGIN);
    let new_acc = callee_b.op(
        arm_ready,
        OpKind::Binary {
            op: crate::jir::semantic::BinaryOp::Add,
            l: cur_acc,
            r: f_val,
            ty: i32_ty,
        },
        i32_ty,
        NO_ORIGIN,
    );
    let re_acc = callee_b.op(
        arm_ready,
        OpKind::BorrowView {
            root: Root::Value(p_acc),
            path: vec![Proj::Deref],
            mutable: true,
        },
        ref_i32_ty,
        NO_ORIGIN,
    );
    callee_b.effect(
        arm_ready,
        OpKind::StoreThrough {
            ptr: re_acc,
            v: new_acc,
        },
        NO_ORIGIN,
    );
    let agg2 = callee_b.op(
        arm_ready,
        OpKind::Aggregate {
            ty: state_ty,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        state_ty,
        NO_ORIGIN,
    );
    callee_b.effect(
        arm_ready,
        OpKind::StoreThrough {
            ptr: p_state,
            v: agg2,
        },
        NO_ORIGIN,
    );
    callee_b.terminate(arm_ready, RTerm::Goto(BlockTarget::bare(ret_block)));

    callee_b.terminate(ret_block, RTerm::Return(None));
    let mut callee_func = callee_b.finish();

    let mut caller_b = FuncBuilder::new(item(11), signature(vec![i32_ty], i32_ty));
    let x = caller_b.param(i32_ty, NO_ORIGIN);
    let init_s = caller_b.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: state_ty,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        state_ty,
        NO_ORIGIN,
    );
    let acc_cell = caller_b.cell(i32_ty, true, NO_ORIGIN);
    caller_b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(acc_cell), NO_ORIGIN);
    caller_b.effect(
        FuncBuilder::ENTRY,
        OpKind::CellStore {
            cell: acc_cell,
            v: x,
        },
        NO_ORIGIN,
    );
    let s_ptr = caller_b.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(init_s),
            path: Vec::new(),
            mutable: true,
        },
        ref_state_ty,
        NO_ORIGIN,
    );
    let a_ptr = caller_b.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Cell(acc_cell),
            path: Vec::new(),
            mutable: true,
        },
        ref_i32_ty,
        NO_ORIGIN,
    );
    caller_b.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(10),
                link_name: StrId(0),
            },
            args: vec![s_ptr, x, a_ptr],
            track_caller: CallerLocation::None,
            semantic: crate::jir::semantic::CallSemantic::Ordinary,
        },
        NO_ORIGIN,
    );
    let out_a = caller_b.op(
        FuncBuilder::ENTRY,
        OpKind::CellLoad(acc_cell),
        i32_ty,
        NO_ORIGIN,
    );
    caller_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out_a)));
    let mut caller_func = caller_b.finish();

    let p0 = flat_param_with(Some(&callee_func), &interns.types, ref_state_ty, true)
        .expect("mut_enum param");
    let p2 = flat_param_with(Some(&callee_func), &interns.types, ref_i32_ty, true)
        .expect("scalar_ref param");
    assert!(p0.is_mut_enum());
    assert!(p2.is_scalar_ref());
    let sig = FlatSig {
        params: vec![Some(p0), None, Some(p2)],
        result: None,
        spill: 4,
        returns_out_field: true,
    };
    let mut plan = AbiPlan {
        spill_names: allocate_spill_names(4, &BTreeMap::new()).expect("spill names"),
        ..AbiPlan::default()
    };
    plan.flat.insert(item(10), sig.clone());
    plan.names.insert(item(10), JsName::new("step".to_owned()));

    rewrite_callee_with(&mut callee_func, &sig, Some(&interns.types));
    unbox_scalar_ref_cells(&mut callee_func, &interns.types);
    callee_func.verify(&interns.types).expect("callee verifies");
    assert!(!callee_func.cells[CellId(0)].boxed, "callee cell unboxed");

    rewrite_calls(&mut caller_func, &plan, Some(&interns.types));
    unbox_scalar_ref_cells(&mut caller_func, &interns.types);
    caller_func.verify(&interns.types).expect("caller verifies");
    assert!(!caller_func.cells[CellId(0)].boxed, "caller cell unboxed");

    let opts = Opts::default().with_optimized();
    let mut stats = crate::opt::OptStats::default();
    crate::opt::optimize(
        &mut callee_func,
        &interns.types,
        &interns,
        &opts,
        &mut stats,
    )
    .expect("callee optimizes");
    assert!(
        callee_func
            .blocks
            .iter()
            .flat_map(RBlock::all_ops)
            .any(|op| matches!(op.kind, OpKind::Binary { .. })),
        "optimized callee kept Add in Ready branch: {callee_func:#?}"
    );
    crate::opt::optimize(
        &mut caller_func,
        &interns.types,
        &interns,
        &opts,
        &mut stats,
    )
    .expect("caller optimizes");

    let plan_callee =
        crate::lower::fuse::plan_raw(&callee_func, None, &interns.types, &interns, &opts);
    crate::lower::structure::structure_raw(&callee_func, &plan_callee, &interns.types)
        .expect("callee structures");
    let plan_caller =
        crate::lower::fuse::plan_raw(&caller_func, None, &interns.types, &interns, &opts);
    crate::lower::structure::structure_raw(&caller_func, &plan_caller, &interns.types)
        .expect("caller structures");
}

#[test]
fn pin_transparent_ref_is_not_scalar_or_mut_enum_flattened() {
    let mut types = TypeTable::default();
    let i32_ty = TypeId(200);
    let ref_i32_ty = TypeId(201);
    let pin_i32_ty = TypeId(202);
    let non_slot_ref_ty = TypeId(203);
    let mut i32_desc = descriptor(
        i32_ty,
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W32,
        },
    );
    i32_desc.js.shape = JsShape::Int(crate::jir::types::IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    types.insert(i32_desc);

    let mut ref_i32_desc = descriptor(
        ref_i32_ty,
        TypeKind::Reference {
            pointee: i32_ty,
            mutable: true,
        },
    );
    ref_i32_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    types.insert(ref_i32_desc);

    // `Pin<&mut i32>` peels to `&mut i32` but is itself an ADT with `transparent = Some(...)`.
    let mut pin_i32_desc = descriptor(
        pin_i32_ty,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 202,
            },
            args: vec![ref_i32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
    );
    pin_i32_desc.js.transparent = Some(crate::jir::types::TransparentField {
        field: FieldIdx(0),
        ty: ref_i32_ty,
    });
    pin_i32_desc.js.peeled = ref_i32_ty;
    pin_i32_desc.js.shape = JsShape::Pointer(PointerForm::Thin);
    types.insert(pin_i32_desc);

    // A reference without `PointerForm::Slot` (e.g. Thin) is not scalar-ref flattened.
    let mut non_slot_desc = descriptor(
        non_slot_ref_ty,
        TypeKind::Reference {
            pointee: i32_ty,
            mutable: true,
        },
    );
    non_slot_desc.js.shape = JsShape::Pointer(PointerForm::Thin);
    types.insert(non_slot_desc);

    assert!(
        flat_param_with(None, &types, ref_i32_ty, true).is_some_and(|p| p.is_scalar_ref()),
        "plain &mut i32 with PointerForm::Slot must flatten"
    );
    assert!(
        flat_param_with(None, &types, pin_i32_ty, true).is_none_or(|p| !p.by_ref()),
        "Pin<&mut i32> must not flatten via peeled Reference"
    );
    assert!(
        flat_param_with(None, &types, non_slot_ref_ty, true).is_none_or(|p| !p.is_scalar_ref()),
        "Reference without PointerForm::Slot must not scalar-ref flatten"
    );
}

#[test]
fn mut_enum_rewrite_preserves_scalar_return_value() {
    let mut interns = interns();
    let i32_ty = TypeId(300);
    let state_ty = TypeId(301);
    let ref_state_ty = TypeId(302);
    let mut i32_desc = descriptor(
        i32_ty,
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W32,
        },
    );
    i32_desc.js.shape = JsShape::Int(crate::jir::types::IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    interns.types.insert(i32_desc);
    let idle_name = interns.intern_str("Idle");
    let active_name = interns.intern_str("Active");
    let val_name = interns.intern_str("v");
    let mut state_desc = descriptor(
        state_ty,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 301,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    crate::jir::types::VariantDescriptor {
                        name: idle_name,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    crate::jir::types::VariantDescriptor {
                        name: active_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(val_name),
                            ty: i32_ty,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
    );
    state_desc.js.is_indirect = true;
    state_desc.js.needs_clone = true;
    state_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(state_desc);
    interns.types.insert(descriptor(
        ref_state_ty,
        TypeKind::Reference {
            pointee: state_ty,
            mutable: true,
        },
    ));

    let mut b = FuncBuilder::new(item(310), signature(vec![ref_state_ty, i32_ty], i32_ty));
    let p_s = b.param(ref_state_ty, NO_ORIGIN);
    let p_i = b.param(i32_ty, NO_ORIGIN);
    let agg = b.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: state_ty,
            variant: 1,
            active_field: None,
            fields: vec![p_i],
        },
        state_ty,
        NO_ORIGIN,
    );
    b.effect(
        FuncBuilder::ENTRY,
        OpKind::StoreThrough { ptr: p_s, v: agg },
        NO_ORIGIN,
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p_i)));
    let mut func = b.finish();

    let p0 =
        flat_param_with(Some(&func), &interns.types, ref_state_ty, true).expect("mut_enum param");
    let sig = FlatSig {
        params: vec![Some(p0), None],
        result: None,
        spill: 2,
        returns_out_field: false,
    };
    rewrite_callee_with(&mut func, &sig, Some(&interns.types));
    func.verify(&interns.types)
        .expect("callee returning scalar verifies");
    assert!(
        func.blocks
            .iter()
            .any(|block| matches!(block.term, RTerm::Return(Some(v)) if v == p_i)),
        "Return block after mut_enum split must keep Return(Some(p_i)): {:#?}",
        func.blocks
    );
}

#[test]
fn mutated_recursive_by_value_param_is_not_flattened() {
    let mut interns = interns();
    let u32_ty = TypeId(400);
    let inner_ty = TypeId(401);
    let outer_ty = TypeId(402);
    let mut_ref_outer_ty = TypeId(403);

    let mut u32_desc = descriptor(
        u32_ty,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
    );
    u32_desc.js.shape = JsShape::Int(crate::jir::types::IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(u32_desc);

    let a_name = interns.intern_str("a");
    let b_name = interns.intern_str("b");
    let inner_name = interns.intern_str("inner");
    let extra_name = interns.intern_str("extra");
    let inner_v = interns.intern_str("Inner");
    let outer_v = interns.intern_str("Outer");
    let mutate_direct_link = interns.intern_str("mutate_outer_direct");
    let mutate_borrow_link = interns.intern_str("mutate_outer_borrow");
    let read_only_link = interns.intern_str("read_outer_only");
    let touch_ref_link = interns.intern_str("touch_outer_ref");

    let inner_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(a_name),
            ty: u32_ty,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(b_name),
            ty: u32_ty,
            offset: 4,
        },
    ];
    let mut inner_desc = descriptor(
        inner_ty,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 401,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: inner_v,
                fields: IndexVec::from(inner_fields),
                meta: StructMeta::default(),
            },
        },
    );
    inner_desc.layout = LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap());
    inner_desc.js.is_indirect = true;
    inner_desc.js.needs_clone = true;
    interns.types.insert(inner_desc);

    let outer_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(inner_name),
            ty: inner_ty,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(extra_name),
            ty: u32_ty,
            offset: 8,
        },
    ];
    let mut outer_desc = descriptor(
        outer_ty,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 402,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: outer_v,
                fields: IndexVec::from(outer_fields),
                meta: StructMeta::default(),
            },
        },
    );
    outer_desc.layout = LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap());
    outer_desc.js.is_indirect = true;
    outer_desc.js.needs_clone = true;
    interns.types.insert(outer_desc);

    interns.types.insert(descriptor(
        mut_ref_outer_ty,
        TypeKind::Reference {
            pointee: outer_ty,
            mutable: true,
        },
    ));

    // Confirm `Outer` has a `RecursiveShape`.
    let shape = recursive_shape(&interns.types, outer_ty).expect("nested struct is recursive");
    assert_eq!(shape.fields(), 3);

    // 1. Callee mutates `outer.extra = 0` directly via `SetField`.
    let mut cb = FuncBuilder::new(item(20), signature(vec![outer_ty], u32_ty));
    let p_outer = cb.param(outer_ty, NO_ORIGIN);
    let zero = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        u32_ty,
        NO_ORIGIN,
    );
    cb.effect(
        FuncBuilder::ENTRY,
        OpKind::SetField {
            base: p_outer,
            variant: None,
            field: 1,
            v: zero,
        },
        NO_ORIGIN,
    );
    let read = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: p_outer,
            variant: None,
            field: 1,
        },
        u32_ty,
        NO_ORIGIN,
    );
    cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(read)));
    let mutate_direct_func = cb.finish();

    // 2. Callee borrows `&mut outer` and forwards it to a helper call.
    let mut bb = FuncBuilder::new(item(22), signature(vec![outer_ty], u32_ty));
    let p_outer_b = bb.param(outer_ty, NO_ORIGIN);
    let mut_view = bb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(p_outer_b),
            path: Vec::new(),
            mutable: true,
        },
        mut_ref_outer_ty,
        NO_ORIGIN,
    );
    bb.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item(24),
                link_name: touch_ref_link,
            },
            args: vec![mut_view],
            track_caller: CallerLocation::None,
            semantic: crate::jir::semantic::CallSemantic::Ordinary,
        },
        NO_ORIGIN,
    );
    let read_b = bb.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: p_outer_b,
            variant: None,
            field: 1,
        },
        u32_ty,
        NO_ORIGIN,
    );
    bb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(read_b)));
    let mutate_borrow_func = bb.finish();

    // 3. Control: read-only recursive by-value callee (should flatten!).
    let mut rb = FuncBuilder::new(item(23), signature(vec![outer_ty], u32_ty));
    let p_outer_r = rb.param(outer_ty, NO_ORIGIN);
    let read_r = rb.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: p_outer_r,
            variant: None,
            field: 1,
        },
        u32_ty,
        NO_ORIGIN,
    );
    rb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(read_r)));
    let read_only_func = rb.finish();

    // Helper taking `&mut Outer`.
    let mut tb = FuncBuilder::new(item(24), signature(vec![mut_ref_outer_ty], UNIT));
    let _p_ref = tb.param(mut_ref_outer_ty, NO_ORIGIN);
    tb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let touch_ref_func = tb.finish();

    // Caller constructs `Outer` and calls all three callees.
    let mut kb = FuncBuilder::new(item(21), signature(vec![u32_ty], u32_ty));
    let p_x = kb.param(u32_ty, NO_ORIGIN);
    let mut call_with_outer = |callee_item: ItemId, link_name: StrId| {
        let inner_v_id = kb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: inner_ty,
                variant: 0,
                active_field: None,
                fields: vec![p_x, p_x],
            },
            inner_ty,
            NO_ORIGIN,
        );
        let outer_v_id = kb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: outer_ty,
                variant: 0,
                active_field: None,
                fields: vec![inner_v_id, p_x],
            },
            outer_ty,
            NO_ORIGIN,
        );
        kb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_item,
                    link_name,
                },
                args: vec![outer_v_id],
                track_caller: CallerLocation::None,
                semantic: crate::jir::semantic::CallSemantic::Ordinary,
            },
            u32_ty,
            NO_ORIGIN,
        )
    };
    let _r1 = call_with_outer(item(20), mutate_direct_link);
    let _r2 = call_with_outer(item(22), mutate_borrow_link);
    let r3 = call_with_outer(item(23), read_only_link);
    kb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r3)));
    let caller_func = kb.finish();

    let make_item = |name: &str, func: &Func, refs: &[&str]| {
        let mut it = link_item(name, refs);
        let body = crate::jir::semantic::Body::Function(crate::jir::semantic::FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: crate::jir::semantic::BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let hash = crate::jir::summary::semantic_hash(&body, &interns);
        let physical = crate::jir::summary::PhysicalSummary::of(&body, &interns.types, hash);
        let summary = crate::jir::summary::ItemSummary::synthetic_available(
            JsName::from(name),
            Some(func.item),
        )
        .with_hashes(hash, hash)
        .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
        .with_physical(physical)
        .with_class(ItemClass::AGGREGATE);
        it.jir = crate::item::LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            std::sync::Arc::new(interns.clone()),
        );
        it
    };
    let mut table = BTreeMap::new();
    table.insert(
        JsName::new("mutate_outer_direct".to_owned()),
        make_item("mutate_outer_direct", &mutate_direct_func, &[]),
    );
    table.insert(
        JsName::new("mutate_outer_borrow".to_owned()),
        make_item(
            "mutate_outer_borrow",
            &mutate_borrow_func,
            &["touch_outer_ref"],
        ),
    );
    table.insert(
        JsName::new("read_outer_only".to_owned()),
        make_item("read_outer_only", &read_only_func, &[]),
    );
    table.insert(
        JsName::new("touch_outer_ref".to_owned()),
        make_item("touch_outer_ref", &touch_ref_func, &[]),
    );
    table.insert(
        JsName::new("entry".to_owned()),
        make_item(
            "entry",
            &caller_func,
            &[
                "mutate_outer_direct",
                "mutate_outer_borrow",
                "read_outer_only",
            ],
        ),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(
        JsName::new("mutate_outer_direct".to_owned()),
        Ok(mutate_direct_func),
    );
    funcs.insert(
        JsName::new("mutate_outer_borrow".to_owned()),
        Ok(mutate_borrow_func),
    );
    funcs.insert(
        JsName::new("read_outer_only".to_owned()),
        Ok(read_only_func),
    );
    funcs.insert(
        JsName::new("touch_outer_ref".to_owned()),
        Ok(touch_ref_func),
    );
    funcs.insert(JsName::new("entry".to_owned()), Ok(caller_func));

    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_flat_abi(true);
    let plan = plan_excluding(&table, &funcs, &opts, &BTreeSet::new());
    assert!(
        plan.flat.contains_key(&item(23)),
        "control: read-only recursive by-value parameter should flatten"
    );
    assert!(
        !plan.flat.contains_key(&item(20)),
        "SetField-mutated recursive by-value parameter must not flatten"
    );
    assert!(
        !plan.flat.contains_key(&item(22)),
        "mutably-borrowed recursive by-value parameter must not flatten"
    );
}

#[test]
fn product_node_keeps_raw_slot_pointers_and_zst_refs_as_single_value() {
    let mut interns = interns();
    let u8_ty = TypeId(500);
    let raw_ptr_ty = TypeId(501);
    let non_null_ty = TypeId(502);
    let ref_u8_ty = TypeId(503);
    let ref_unit_ty = TypeId(504);
    let args_ty = TypeId(505);

    let mut u8_desc = descriptor(
        u8_ty,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
    );
    u8_desc.layout = LayoutFacts::sized(1, std::num::NonZeroU64::MIN);
    interns.types.insert(u8_desc);

    let mut raw_desc = descriptor(
        raw_ptr_ty,
        TypeKind::RawPointer {
            pointee: u8_ty,
            mutable: false,
        },
    );
    raw_desc.layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
    raw_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(raw_desc);

    let ptr_name = interns.intern_str("pointer");
    let nn_v = interns.intern_str("NonNull");
    let tpl_name = interns.intern_str("template");
    let args_name = interns.intern_str("args");
    let args_v = interns.intern_str("Arguments");

    let nn_fields = vec![FieldDescriptor {
        key: FieldKey::Transparent,
        ty: raw_ptr_ty,
        offset: 0,
    }];
    let mut nn_desc = descriptor(
        non_null_ty,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 502,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: nn_v,
                fields: IndexVec::from(nn_fields),
                meta: StructMeta::default(),
            },
        },
    );
    nn_desc.layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
    nn_desc.js.transparent = Some(crate::jir::types::TransparentField {
        ty: raw_ptr_ty,
        field: FieldIdx(0),
    });
    nn_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(nn_desc);

    let mut ref_u8_desc = descriptor(
        ref_u8_ty,
        TypeKind::Reference {
            pointee: u8_ty,
            mutable: false,
        },
    );
    ref_u8_desc.layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
    ref_u8_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(ref_u8_desc);

    let mut ref_unit_desc = descriptor(
        ref_unit_ty,
        TypeKind::Reference {
            pointee: UNIT,
            mutable: false,
        },
    );
    ref_unit_desc.layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
    ref_unit_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(ref_unit_desc);

    let args_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(tpl_name),
            ty: non_null_ty,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(args_name),
            ty: raw_ptr_ty,
            offset: 4,
        },
    ];
    let mut args_desc = descriptor(
        args_ty,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 505,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: args_v,
                fields: IndexVec::from(args_fields),
                meta: StructMeta::default(),
            },
        },
    );
    args_desc.layout = LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap());
    args_desc.js.is_indirect = true;
    args_desc.js.needs_clone = true;
    interns.types.insert(args_desc);

    assert_eq!(
        product_node(&interns.types, raw_ptr_ty, 0),
        Some(ProductNode::Leaf {
            ty: raw_ptr_ty,
            components: vec![LaneComponent::Value],
        }),
        "raw PointerForm::Slot must stay a single Value lane (can hold bare int / tagged addr)"
    );
    assert_eq!(
        product_node(&interns.types, non_null_ty, 0),
        Some(ProductNode::Leaf {
            ty: non_null_ty,
            components: vec![LaneComponent::Value],
        }),
        "transparent NonNull<T> over RawPointer must stay a single Value lane"
    );
    assert_eq!(
        product_node(&interns.types, ref_unit_ty, 0),
        Some(ProductNode::Leaf {
            ty: ref_unit_ty,
            components: vec![LaneComponent::Value],
        }),
        "ZST reference &() with PointerForm::Slot must stay a single Value lane"
    );
    assert_eq!(
        product_node(&interns.types, ref_u8_ty, 0),
        Some(ProductNode::Leaf {
            ty: ref_u8_ty,
            components: vec![LaneComponent::Buffer, LaneComponent::Offset],
        }),
        "non-ZST &u8 reference with PointerForm::Slot still splits into (Buffer, Offset)"
    );
    assert!(
        recursive_shape(&interns.types, args_ty).is_none(),
        "struct of raw slot pointers (core::fmt::Arguments) must not recursively split into buf/off"
    );
    let _ = ptr_name;
}

#[test]
fn sentinel_result_shape_accepts_needs_drop_zst_err_and_rejects_boundaries() {
    let mut interns = interns();
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_f0 = interns.intern_str("_0");
    let t_drop_res = TypeId(900);
    let t_zst_err_res = TypeId(901);
    let t_host_res = TypeId(902);

    let make_res =
        |id: TypeId, ok_ty: TypeId, err_ty: TypeId, needs_drop: bool, boundary: PinnedBoundary| {
            let mut d = descriptor(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: id.0 as u64,
                    },
                    args: vec![ok_ty, err_ty],
                    abi: NominalAbi::Rust,
                    boundary,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            crate::jir::types::VariantDescriptor {
                                name: s_ok,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: ok_ty,
                                    offset: 4,
                                }]),
                                logical_discr: 0,
                            },
                            crate::jir::types::VariantDescriptor {
                                name: s_err,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: err_ty,
                                    offset: 4,
                                }]),
                                logical_discr: 1,
                            },
                        ]),
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: Some(VariantIdx(0)),
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
            );
            d.layout = LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()).with_drop(
                if needs_drop {
                    DropKind::Structural
                } else {
                    DropKind::None
                },
            );
            d.js.is_indirect = true;
            d.js.needs_clone = true;
            d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            d
        };

    for (id, ok_ty, err_ty, needs_drop, boundary) in [
        (t_drop_res, U32, U32, true, PinnedBoundary::None),
        (t_zst_err_res, U32, UNIT, true, PinnedBoundary::None),
        (t_host_res, U32, U32, false, PinnedBoundary::Host),
    ] {
        interns
            .types
            .insert(make_res(id, ok_ty, err_ty, needs_drop, boundary));
        interns
            .types
            .set_specialized_enum_repr(id, SpecializedEnumRepr::IntTag { fieldless: false });
    }

    let drop_shape = sentinel_result_shape(&interns.types, t_drop_res)
        .expect("needs_drop Result must be eligible for SentinelResult");
    assert_eq!(drop_shape.ok_variant, 0);
    assert_eq!(
        drop_shape.ok_payload,
        SentinelOkPayload::Single { field: 0, ty: U32 }
    );
    assert_eq!(drop_shape.err_variant, 1);
    assert_eq!(drop_shape.err_field, Some((0, U32)));
    assert_eq!(drop_shape.fields(), 2);

    let zst_err_shape = sentinel_result_shape(&interns.types, t_zst_err_res)
        .expect("ZST-err Result must be eligible for SentinelResult");
    assert_eq!(zst_err_shape.err_field, None);
    assert_eq!(zst_err_shape.fields(), 1);

    assert!(
        sentinel_result_shape(&interns.types, t_host_res).is_none(),
        "Host-boundary enum must not use SentinelResult"
    );
}

#[test]
fn sentinel_result_plans_recursive_needs_drop_invoke_and_escaping_callers() {
    use crate::jir::semantic::{BasicBlock, Body, FnBody, Terminator};
    use crate::jir::summary::{ItemSummary, PhysicalSummary};

    let mut interns = interns();
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_f0 = interns.intern_str("_0");
    let s_eval = interns.intern_str("eval");
    let t_drop_res = TypeId(910);

    let mut res_desc = descriptor(
        t_drop_res,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 910,
            },
            args: vec![U32, U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    crate::jir::types::VariantDescriptor {
                        name: s_ok,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: U32,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    crate::jir::types::VariantDescriptor {
                        name: s_err,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: U32,
                            offset: 4,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: Some(VariantIdx(0)),
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
    );
    res_desc.layout = LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap())
        .with_drop(DropKind::Structural);
    res_desc.js.is_indirect = true;
    res_desc.js.needs_clone = true;
    res_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(res_desc);
    interns
        .types
        .set_specialized_enum_repr(t_drop_res, SpecializedEnumRepr::IntTag { fieldless: false });
    let shared = std::sync::Arc::new(interns);

    // Recursive `eval(x: u32) -> Result<u32, u32>` with `RTerm::Invoke` self-call and `?`.
    let eval_id = item(10);
    let mut eb = FuncBuilder::new(eval_id, signature(vec![U32], t_drop_res));
    let x = eb.param(U32, NO_ORIGIN);
    let b_rec = eb.block();
    let b_norm = eb.block();
    let b_unwind = eb.block();
    let b_ok = eb.block();
    let b_err = eb.block();
    let b_base = eb.block();
    eb.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: x,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, b_base)],
            default: BlockTarget::bare(b_rec),
        },
    );
    let base_ok = eb.op(
        b_base,
        OpKind::Aggregate {
            ty: t_drop_res,
            variant: 0,
            active_field: None,
            fields: vec![x],
        },
        t_drop_res,
        NO_ORIGIN,
    );
    eb.terminate(b_base, RTerm::Return(Some(base_ok)));

    let sub = eb.invoke_op(
        b_rec,
        CallLikeThrowingOpKind::Call {
            callee: RCallee::Direct {
                item: eval_id,
                link_name: s_eval,
            },
            args: vec![x],
            track_caller: CallerLocation::None,
            semantic: crate::jir::semantic::CallSemantic::Ordinary,
        },
        t_drop_res,
        NO_ORIGIN,
        BlockTarget::bare(b_norm),
        BlockTarget::bare(b_unwind),
    );
    eb.terminate(b_unwind, RTerm::Throw(None));
    let discr = eb.op(b_norm, OpKind::Discriminant(sub), U32, NO_ORIGIN);
    eb.terminate(
        b_norm,
        RTerm::Switch {
            scrut: discr,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, b_ok)],
            default: BlockTarget::bare(b_err),
        },
    );
    let ok_v = eb.op(
        b_ok,
        OpKind::Field {
            base: sub,
            variant: Some(0),
            field: 0,
        },
        U32,
        NO_ORIGIN,
    );
    let ret_ok = eb.op(
        b_ok,
        OpKind::Aggregate {
            ty: t_drop_res,
            variant: 0,
            active_field: None,
            fields: vec![ok_v],
        },
        t_drop_res,
        NO_ORIGIN,
    );
    eb.terminate(b_ok, RTerm::Return(Some(ret_ok)));
    let err_v = eb.op(
        b_err,
        OpKind::Field {
            base: sub,
            variant: Some(1),
            field: 0,
        },
        U32,
        NO_ORIGIN,
    );
    let ret_err = eb.op(
        b_err,
        OpKind::Aggregate {
            ty: t_drop_res,
            variant: 1,
            active_field: None,
            fields: vec![err_v],
        },
        t_drop_res,
        NO_ORIGIN,
    );
    eb.terminate(b_err, RTerm::Return(Some(ret_err)));
    let eval_func = eb.finish();

    // Exported escaping caller `entry(x: u32) -> Result<u32, u32> { eval(x) }`.
    let entry_id = item(11);
    let mut mb = FuncBuilder::new(entry_id, signature(vec![U32], t_drop_res));
    let mx = mb.param(U32, NO_ORIGIN);
    let res = mb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: eval_id,
                link_name: s_eval,
            },
            args: vec![mx],
            track_caller: CallerLocation::None,
            semantic: crate::jir::semantic::CallSemantic::Ordinary,
        },
        t_drop_res,
        NO_ORIGIN,
    );
    mb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
    let entry_func = mb.finish();

    let make_link_item = |name: &str, id: ItemId, sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = crate::item::LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            shared.clone(),
        );
        it
    };

    let eval_name = JsName::new("eval".to_owned());
    let entry_name = JsName::new("entry".to_owned());
    let table = BTreeMap::from([
        (
            eval_name.clone(),
            make_link_item("eval", eval_id, eval_func.sig.clone(), false, &["eval"]),
        ),
        (
            entry_name.clone(),
            make_link_item("entry", entry_id, entry_func.sig.clone(), true, &["eval"]),
        ),
    ]);
    let funcs = BTreeMap::from([(eval_name, Ok(eval_func)), (entry_name, Ok(entry_func))]);

    let speed_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let plan = plan_excluding(&table, &funcs, &speed_opts, &BTreeSet::new());
    let sig = plan
        .call_signature(eval_id)
        .expect("recursive needs_drop Invoke Result callee must get SentinelResult");
    assert!(sig.result.as_ref().is_some_and(|r| r.sentinel().is_some()));
    assert_eq!(plan.registers(), 1);
    assert_eq!(plan.sentinel_err_name().map(JsName::as_str), Some("$se"));
    let spills = plan.spill_items();
    assert_eq!(spills.len(), 2);
    assert!(spills.iter().any(|i| i.js.contains("let $r1;")));
    assert!(spills.iter().any(|i| i.js.contains("const $se = {};")));

    // Subset without sentinel items drops `$se`.
    let empty_sub = plan.subset(&BTreeSet::new());
    assert!(empty_sub.sentinel_err_name().is_none());
    assert!(empty_sub.spill_items().is_empty());

    // All optimized release profiles run the unified pipeline and select SentinelResult.
    let size_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSize))
        .with_flat_abi(true);
    let size_plan = plan_excluding(&table, &funcs, &size_opts, &BTreeSet::new());
    assert!(size_plan.has_sentinel_result());

    // OptimizerMode::Off must not select SentinelResult.
    let off_opts = crate::opts::Opts::default().with_flat_abi(true);
    let off_plan = plan_excluding(&table, &funcs, &off_opts, &BTreeSet::new());
    assert!(!off_plan.has_sentinel_result());

    // Chunked mode must not select SentinelResult.
    let chunked_opts = speed_opts.clone().with_module(
        crate::opts::EsmConfig::try_new(
            vec![(
                crate::opts::ChunkName::parse("extra").unwrap(),
                "entry".to_owned(),
            )],
            crate::opts::ChunkName::default(),
            crate::opts::DiscoverChunks::Auto,
            crate::opts::ChunkExt::Js,
        )
        .unwrap(),
    );
    let chunked_plan = plan_excluding(&table, &funcs, &chunked_opts, &BTreeSet::new());
    assert!(!chunked_plan.has_sentinel_result());

    // Attribute-discovered chunks in ESM mode must also disable SentinelResult.
    let discovered_opts = speed_opts.with_module(crate::opts::EsmConfig::default());
    let mut discovered_table = table;
    if let Some(entry_item) = discovered_table.get_mut(&JsName::new("entry".to_owned())) {
        entry_item.linkage = Linkage::exported("entry".into()).with_chunk("island".to_owned());
    }
    let discovered_plan = plan_excluding(
        &discovered_table,
        &funcs,
        &discovered_opts,
        &BTreeSet::new(),
    );
    assert!(!discovered_plan.has_sentinel_result());
}

#[test]
fn zero_offset_slice_specialization_positive_and_negative_cases() {
    use crate::jir::semantic::{
        BasicBlock, BinaryOp, Body, CallSemantic, CastKind, FnBody, StandardOperation, Terminator,
        UnaryOp,
    };
    use crate::jir::summary::{ItemClass, ItemSummary, PhysicalSummary};
    use crate::jir::types::IntFacts;
    use std::sync::Arc;

    const SLICE_U32: TypeId = TypeId(10);
    const REF_SLICE_U32: TypeId = TypeId(11);
    const ARR4_U32: TypeId = TypeId(12);
    const REF_ARR4_U32: TypeId = TypeId(13);
    const PTR_U32: TypeId = TypeId(14);
    const VEC_U32: TypeId = TypeId(15);
    const REF_VEC_U32: TypeId = TypeId(16);
    const UNIT: TypeId = TypeId(17);

    let mut interns = Interns::default();
    let s_leaf = interns.intern_str("leaf");
    let s_mid = interns.intern_str("mid");
    let s_rec = interns.intern_str("rec");
    let s_mixed = interns.intern_str("mixed");
    let s_ptr_off = interns.intern_str("ptr_off");
    let s_exp_rec = interns.intern_str("exp_rec");
    let s_static_ok = interns.intern_str("static_ok");
    let s_static_bad = interns.intern_str("static_bad");
    let s_vec_as_slice = interns.intern_str("vec_as_slice");
    let s_static_arr = interns.intern_str("STATIC_ARR");
    let s_entry = interns.intern_str("entry");

    let js_facts = |peeled: TypeId,
                    int: Option<IntFacts>,
                    is_indirect: bool,
                    needs_clone: bool,
                    pointer_form: Option<PointerForm>| {
        let shape = match (int, pointer_form) {
            (_, Some(pf)) => JsShape::Pointer(pf),
            (Some(i), None) => JsShape::Int(i),
            (None, None) => JsShape::Plain,
        };
        JsFacts {
            is_indirect,
            needs_clone,
            shape,
            ..JsFacts::plain(peeled)
        }
    };

    let scalar_u32 = TypeDescriptor {
        id: U32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: js_facts(
            U32,
            Some(IntFacts {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            false,
            false,
            None,
        ),
    };
    let unit_desc = TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: js_facts(UNIT, None, false, false, None),
    };
    let slice_desc = TypeDescriptor {
        id: SLICE_U32,
        name: None,
        kind: TypeKind::Slice(U32),
        layout: LayoutFacts::unknown(false),
        js: js_facts(SLICE_U32, None, true, false, None),
    };
    let ref_slice_desc = TypeDescriptor {
        id: REF_SLICE_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: SLICE_U32,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: js_facts(
            REF_SLICE_U32,
            None,
            false,
            false,
            Some(PointerForm::FatSlice),
        ),
    };
    let arr_desc = TypeDescriptor {
        id: ARR4_U32,
        name: None,
        kind: TypeKind::Array {
            element: U32,
            length: 4,
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: js_facts(ARR4_U32, None, true, true, None),
    };
    let ref_arr_desc = TypeDescriptor {
        id: REF_ARR4_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: ARR4_U32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: js_facts(REF_ARR4_U32, None, false, false, Some(PointerForm::Thin)),
    };
    let ptr_u32_desc = TypeDescriptor {
        id: PTR_U32,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: U32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: js_facts(PTR_U32, None, false, false, Some(PointerForm::Slot)),
    };
    let vec_desc = TypeDescriptor {
        id: VEC_U32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 0x5ec0_u64,
            },
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: js_facts(VEC_U32, None, true, false, None),
    };
    let ref_vec_desc = TypeDescriptor {
        id: REF_VEC_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: VEC_U32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: js_facts(REF_VEC_U32, None, false, false, Some(PointerForm::Thin)),
    };
    for d in [
        scalar_u32,
        unit_desc,
        slice_desc,
        ref_slice_desc,
        arr_desc,
        ref_arr_desc,
        ptr_u32_desc,
        vec_desc,
        ref_vec_desc,
    ] {
        interns.types.insert(d);
    }
    let shared = Arc::new(interns);

    let build_len_fn = |id: ItemId| {
        let mut b = FuncBuilder::new(id, signature(vec![REF_SLICE_U32], U32));
        let s = b.param(REF_SLICE_U32, NO_ORIGIN);
        let len = b.op(
            FuncBuilder::ENTRY,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s,
                ty: REF_SLICE_U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(len)));
        b.finish()
    };

    let leaf_id = item(100);
    let mid_id = item(101);
    let rec_id = item(102);
    let mixed_id = item(103);
    let ptr_off_id = item(104);
    let uncalled_id = item(105);
    let exp_rec_id = item(106);
    let static_ok_id = item(107);
    let static_bad_id = item(108);
    let vec_as_slice_id = item(109);
    let entry_id = item(110);
    let dead_inlined_id = item(111);

    let leaf_fn = build_len_fn(leaf_id);
    let mixed_fn = build_len_fn(mixed_id);
    let ptr_off_fn = build_len_fn(ptr_off_id);
    let uncalled_fn = build_len_fn(uncalled_id);
    let static_ok_fn = build_len_fn(static_ok_id);
    let static_bad_fn = build_len_fn(static_bad_id);

    // Unreachable dead helper (as left behind after JIR inlining): internal linkage, zero JIR
    // callers, still forwards its own slice param to `leaf`. Must NOT poison `leaf`!
    let dead_inlined_fn = {
        let mut b = FuncBuilder::new(dead_inlined_id, signature(vec![REF_SLICE_U32], U32));
        let s = b.param(REF_SLICE_U32, NO_ORIGIN);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: leaf_id,
                    link_name: s_leaf,
                },
                args: vec![s],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        b.finish()
    };

    // `mid(s)` forwards `s` to `leaf(s)` and `rec(s)`.
    let mid_fn = {
        let mut b = FuncBuilder::new(mid_id, signature(vec![REF_SLICE_U32], U32));
        let s = b.param(REF_SLICE_U32, NO_ORIGIN);
        let _ = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: leaf_id,
                    link_name: s_leaf,
                },
                args: vec![s],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: rec_id,
                    link_name: s_rec,
                },
                args: vec![s],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        b.finish()
    };

    // `rec(s)` recursively forwards prefix subslice `&s[..2]` (`from: 0`) to `rec` and `s` to `leaf`.
    let rec_fn = {
        let mut b = FuncBuilder::new(rec_id, signature(vec![REF_SLICE_U32], U32));
        let s = b.param(REF_SLICE_U32, NO_ORIGIN);
        let prefix = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(s),
                path: vec![
                    Proj::Deref,
                    Proj::Subslice {
                        from: 0,
                        to: 2,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_SLICE_U32,
            NO_ORIGIN,
        );
        let _ = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: rec_id,
                    link_name: s_rec,
                },
                args: vec![prefix],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: leaf_id,
                    link_name: s_leaf,
                },
                args: vec![s],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        b.finish()
    };

    // `exp_rec(s)` is exported and self-recursive: its canonical entry can pass non-zero `off`.
    let exp_rec_fn = {
        let mut b = FuncBuilder::new(exp_rec_id, signature(vec![REF_SLICE_U32], U32));
        let s = b.param(REF_SLICE_U32, NO_ORIGIN);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: exp_rec_id,
                    link_name: s_exp_rec,
                },
                args: vec![s],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        b.finish()
    };

    // `entry(v: &Vec<u32>, arr: &[u32; 4])`: exercises all positive and negative call patterns.
    let entry_fn = {
        let mut b = FuncBuilder::new(entry_id, signature(vec![REF_VEC_U32, REF_ARR4_U32], U32));
        let v = b.param(REF_VEC_U32, NO_ORIGIN);
        let arr = b.param(REF_ARR4_U32, NO_ORIGIN);
        let e = FuncBuilder::ENTRY;
        let vec_sl = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: vec_as_slice_id,
                    link_name: s_vec_as_slice,
                },
                args: vec![v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            REF_SLICE_U32,
            NO_ORIGIN,
        );
        let arr_sl = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: arr,
                from: REF_ARR4_U32,
                to: REF_SLICE_U32,
            },
            REF_SLICE_U32,
            NO_ORIGIN,
        );
        // Unpoolable constant slice (`len > SLICE_POOL_MAX_ELEMS` = 64) stays guaranteed `$o === 0`
        // even when Stage 6 `hoist_consts::pool_small_slice_consts` is active.
        let const_sl = b.op(
            e,
            OpKind::Const(ConstTree::Slice(vec![
                ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32
                };
                crate::link::SLICE_POOL_MAX_ELEMS + 1
            ])),
            REF_SLICE_U32,
            NO_ORIGIN,
        );
        // Positive calls into `mid` (all zero-offset).
        let _ = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mid_id,
                    link_name: s_mid,
                },
                args: vec![vec_sl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        let _ = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mid_id,
                    link_name: s_mid,
                },
                args: vec![arr_sl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        let _ = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mid_id,
                    link_name: s_mid,
                },
                args: vec![const_sl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        // Mixed caller: `vec_sl` (off 0) + `&vec_sl[1..3]` (non-zero off) -> `mixed` stays 3-arg.
        let sub_nonzero = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(vec_sl),
                path: vec![
                    Proj::Deref,
                    Proj::Subslice {
                        from: 1,
                        to: 3,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_SLICE_U32,
            NO_ORIGIN,
        );
        let _ = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mixed_id,
                    link_name: s_mixed,
                },
                args: vec![vec_sl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        let _ = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: mixed_id,
                    link_name: s_mixed,
                },
                args: vec![sub_nonzero],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        // `PtrAdd` (`BinaryOp::Offset`) with offset 1 -> `SliceView` -> `ptr_off` stays 3-arg.
        let base_ptr = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: vec_sl,
                from: REF_SLICE_U32,
                to: PTR_U32,
            },
            PTR_U32,
            NO_ORIGIN,
        );
        let one = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        let bumped = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: base_ptr,
                r: one,
                ty: PTR_U32,
            },
            PTR_U32,
            NO_ORIGIN,
        );
        let off_view = b.op(
            e,
            OpKind::SliceView {
                ptr: bumped,
                len: one,
            },
            REF_SLICE_U32,
            NO_ORIGIN,
        );
        let _ = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ptr_off_id,
                    link_name: s_ptr_off,
                },
                args: vec![off_view],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        // Exported self-recursive callee called with `vec_sl`.
        let _ = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: exp_rec_id,
                    link_name: s_exp_rec,
                },
                args: vec![vec_sl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        // `StaticSlice { start: 0 }` vs `StaticSlice { start: 2 }`.
        let static_ref = StaticRef {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 999,
            },
            link_name: s_static_arr,
        };
        let st0 = b.op(
            e,
            OpKind::Const(ConstTree::StaticSlice {
                target: static_ref,
                path: Vec::new(),
                start: 0,
                length: 4,
            }),
            REF_SLICE_U32,
            NO_ORIGIN,
        );
        let st2 = b.op(
            e,
            OpKind::Const(ConstTree::StaticSlice {
                target: static_ref,
                path: Vec::new(),
                start: 2,
                length: 2,
            }),
            REF_SLICE_U32,
            NO_ORIGIN,
        );
        let _ = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: static_ok_id,
                    link_name: s_static_ok,
                },
                args: vec![st0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        let r = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: static_bad_id,
                    link_name: s_static_bad,
                },
                args: vec![st2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(e, RTerm::Return(Some(r)));
        b.finish()
    };

    let make_link_item = |name: &str, id: ItemId, sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = crate::item::LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            shared.clone(),
        );
        it
    };

    let _ = s_entry;
    let table = BTreeMap::from([
        (
            JsName::new("leaf".to_owned()),
            make_link_item("leaf", leaf_id, leaf_fn.sig.clone(), false, &[]),
        ),
        (
            JsName::new("mid".to_owned()),
            make_link_item("mid", mid_id, mid_fn.sig.clone(), false, &["leaf", "rec"]),
        ),
        (
            JsName::new("rec".to_owned()),
            make_link_item("rec", rec_id, rec_fn.sig.clone(), false, &["rec", "leaf"]),
        ),
        (
            JsName::new("mixed".to_owned()),
            make_link_item("mixed", mixed_id, mixed_fn.sig.clone(), false, &[]),
        ),
        (
            JsName::new("ptr_off".to_owned()),
            make_link_item("ptr_off", ptr_off_id, ptr_off_fn.sig.clone(), false, &[]),
        ),
        (
            JsName::new("uncalled".to_owned()),
            make_link_item("uncalled", uncalled_id, uncalled_fn.sig.clone(), false, &[]),
        ),
        (
            JsName::new("exp_rec".to_owned()),
            make_link_item(
                "exp_rec",
                exp_rec_id,
                exp_rec_fn.sig.clone(),
                true,
                &["exp_rec"],
            ),
        ),
        (
            JsName::new("static_ok".to_owned()),
            make_link_item(
                "static_ok",
                static_ok_id,
                static_ok_fn.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::new("static_bad".to_owned()),
            make_link_item(
                "static_bad",
                static_bad_id,
                static_bad_fn.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::new("dead_inlined".to_owned()),
            make_link_item(
                "dead_inlined",
                dead_inlined_id,
                dead_inlined_fn.sig.clone(),
                false,
                &["leaf"],
            ),
        ),
        (
            JsName::new("entry".to_owned()),
            make_link_item(
                "entry",
                entry_id,
                entry_fn.sig.clone(),
                true,
                &[
                    "mid",
                    "mixed",
                    "ptr_off",
                    "exp_rec",
                    "static_ok",
                    "static_bad",
                    "vec_as_slice",
                    // Stale baseline ref to an already-inlined helper (just like `earcut_linked`
                    // referencing inlined `cure_local_intersections_sl`):
                    "dead_inlined",
                ],
            ),
        ),
    ]);
    let funcs = BTreeMap::from([
        (JsName::new("leaf".to_owned()), Ok(leaf_fn)),
        (JsName::new("mid".to_owned()), Ok(mid_fn)),
        (JsName::new("rec".to_owned()), Ok(rec_fn)),
        (JsName::new("mixed".to_owned()), Ok(mixed_fn)),
        (JsName::new("ptr_off".to_owned()), Ok(ptr_off_fn)),
        (JsName::new("uncalled".to_owned()), Ok(uncalled_fn)),
        (JsName::new("exp_rec".to_owned()), Ok(exp_rec_fn)),
        (JsName::new("static_ok".to_owned()), Ok(static_ok_fn)),
        (JsName::new("static_bad".to_owned()), Ok(static_bad_fn)),
        (JsName::new("dead_inlined".to_owned()), Ok(dead_inlined_fn)),
        (JsName::new("entry".to_owned()), Ok(entry_fn)),
    ]);

    let speed_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let native_vec_heap = crate::analysis::heap::HeapPlan::default().with_native_vec(true);
    let plan = plan_excluding_with_fat_str(
        &table,
        &funcs,
        &speed_opts,
        &BTreeSet::new(),
        false,
        Some(&native_vec_heap),
        None,
    );

    // Custom `#[global_allocator]` (`native_vec_enabled: false` / `heap: None`) must NOT assume
    // `NativeVecAsSlice` returns `$o === 0` (regression for `bytes::test_bytes_odd_alloc`),
    // while static-backed slices (`static_ok`) still specialize cleanly.
    let custom_alloc_plan = plan_excluding(&table, &funcs, &speed_opts, &BTreeSet::new());
    let mid_custom = custom_alloc_plan
        .call_signature(mid_id)
        .expect("mid flattened")
        .params[0]
        .as_ref()
        .expect("mid slice param");
    assert!(
        !mid_custom.is_off_zero_slice(),
        "mid MUST NOT be off_zero when native_vec_enabled is false: {mid_custom:?}"
    );
    assert!(
        custom_alloc_plan
            .call_signature(static_ok_id)
            .expect("static_ok flattened")
            .params[0]
            .as_ref()
            .expect("static_ok slice param")
            .is_off_zero_slice(),
        "static_ok remains off_zero even without native_vec_enabled"
    );

    // Positive cases: `mid`, `rec`, `leaf`, `static_ok` -> 2-arg zero-offset slices.
    for (label, id) in [
        ("mid", mid_id),
        ("rec", rec_id),
        ("leaf", leaf_id),
        ("static_ok", static_ok_id),
    ] {
        let sig = plan
            .call_signature(id)
            .unwrap_or_else(|| panic!("{label} must be flattened"));
        let p = sig.params[0].as_ref().expect("slice param");
        assert!(p.is_off_zero_slice(), "{label} must be off_zero: {p:?}");
        assert_eq!(p.fields(), 2, "{label} must take 2 JS params");
        assert!(sig.slice_jir_positions().is_empty());
        assert_eq!(sig.off_zero_slice_jir_positions(), vec![0]);
        assert_eq!(sig.recursive_jir_positions().len(), 1);
        assert_eq!(
            plan.decisions
                .get(&JsName::new(label.to_owned()))
                .and_then(|d| d.decision.shape()),
            Some("slice(2)"),
            "{label} decision shape must be slice(2)"
        );
    }

    // Negative cases: `mixed`, `ptr_off`, `uncalled`, `exp_rec`, `static_bad` -> stay 3-arg!
    for (label, id) in [
        ("mixed", mixed_id),
        ("ptr_off", ptr_off_id),
        ("uncalled", uncalled_id),
        ("exp_rec", exp_rec_id),
        ("static_bad", static_bad_id),
    ] {
        let sig = plan
            .call_signature(id)
            .unwrap_or_else(|| panic!("{label} must still be 3-arg flattened"));
        let p = sig.params[0].as_ref().expect("slice param");
        assert!(
            !p.is_off_zero_slice(),
            "{label} MUST NOT be off_zero: {p:?}"
        );
        assert_eq!(p.fields(), 3, "{label} must keep 3 JS params");
        assert_eq!(sig.slice_jir_positions(), vec![0]);
        assert!(sig.off_zero_slice_jir_positions().is_empty());
        assert!(sig.recursive_jir_positions().is_empty());
    }

    // Small constant slice (`1..=SLICE_POOL_MAX_ELEMS`, e.g. `csv::serializer::tests::bytes`) may
    // be repacked by Stage 6 `pool_small_slice_consts` at non-zero `$o`, so `abi_flat` must keep
    // it 3-arg when `hoist_consts` is active, and only specialize when chunked (no pooling).
    {
        let small_id = item(910);
        let caller_id = item(911);
        let small_fn = {
            let mut b = FuncBuilder::new(
                small_id,
                Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![REF_SLICE_U32],
                    result: U32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let s = b.param(REF_SLICE_U32, NO_ORIGIN);
            let len = b.op(
                e,
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: s,
                    ty: U32,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(len)));
            b.finish()
        };
        let caller_fn = {
            let mut b = FuncBuilder::new(
                caller_id,
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: U32,
                },
            );
            let e = FuncBuilder::ENTRY;
            let small_sl = b.op(
                e,
                OpKind::Const(ConstTree::Slice(vec![
                    ConstTree::Scalar {
                        bits: 7,
                        width: IntWidth::W32
                    };
                    14
                ])),
                REF_SLICE_U32,
                NO_ORIGIN,
            );
            let r = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: small_id,
                        link_name: s_leaf,
                    },
                    args: vec![small_sl],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                U32,
                NO_ORIGIN,
            );
            b.terminate(e, RTerm::Return(Some(r)));
            b.finish()
        };
        let small_table = BTreeMap::from([
            (
                JsName::new("leaf".to_owned()),
                make_link_item("leaf", small_id, small_fn.sig.clone(), false, &[]),
            ),
            (
                JsName::new("entry".to_owned()),
                make_link_item("entry", caller_id, caller_fn.sig.clone(), true, &["leaf"]),
            ),
        ]);
        let small_funcs = BTreeMap::from([
            (JsName::new("leaf".to_owned()), Ok(small_fn)),
            (JsName::new("entry".to_owned()), Ok(caller_fn)),
        ]);
        let small_plan = plan_excluding_with_fat_str(
            &small_table,
            &small_funcs,
            &speed_opts,
            &BTreeSet::new(),
            false,
            Some(&native_vec_heap),
            None,
        );
        let p = small_plan
            .call_signature(small_id)
            .expect("small_const_callee flattened")
            .params[0]
            .as_ref()
            .expect("slice param");
        assert!(
            !p.is_off_zero_slice(),
            "poolable 14-element ConstTree::Slice MUST NOT be off_zero when hoist_consts is active: {p:?}"
        );
        assert_eq!(p.fields(), 3);
    }

    // All optimized profiles run the unified pipeline and specialize zero-offset slices.
    let size_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSize))
        .with_flat_abi(true);
    let size_plan = plan_excluding_with_fat_str(
        &table,
        &funcs,
        &size_opts,
        &BTreeSet::new(),
        false,
        Some(&native_vec_heap),
        None,
    );
    assert!(size_plan.has_off_zero_slice());
    assert_eq!(
        size_plan.call_signature(leaf_id).expect("leaf").params[0]
            .as_ref()
            .expect("slice")
            .fields(),
        2
    );

    // OptimizerMode::Off disables flat ABI and zero-offset specialization.
    let off_opts = crate::opts::Opts::default().with_flat_abi(true);
    let off_plan = plan_excluding(&table, &funcs, &off_opts, &BTreeSet::new());
    assert!(!off_plan.has_off_zero_slice());
}

#[test]
fn jir_param_positions_handles_mixed_expanded_and_physical_params() {
    let mut off_zero = FlatParam::slice(REF_PAIR, vec![REF_PAIR, U32, U32]);
    off_zero.set_off_zero_slice();
    let sig = FlatSig {
        params: vec![
            Some(flat_pair()),              // JIR slots 0, 1 (arity 2)
            Some(FlatParam::i64_pair(U32)), // JIR slot 2
            Some(off_zero),                 // JIR slot 3
            Some(FlatParam::byte_str_param(REF_PAIR, U32, ByteStrParam::Full)), // JIR slot 4
            Some(FlatParam::slice(REF_PAIR, vec![REF_PAIR, U32, U32])), // JIR slot 5
        ],
        result: None,
        spill: 0,
        returns_out_field: false,
    };
    assert_eq!(sig.i64_pair_jir_positions(), vec![2]);
    assert_eq!(sig.off_zero_slice_jir_positions(), vec![3]);
    assert_eq!(sig.byte_str_jir_positions(), vec![(4, ByteStrParam::Full)]);
    assert_eq!(sig.slice_jir_positions(), vec![5]);
    assert_eq!(sig.recursive_jir_positions().len(), 1);
    assert_eq!(sig.recursive_jir_positions()[0].0, 3);
}

#[test]
fn track_b_all_zst_sentinel_result_uses_zero_spills() {
    use crate::jir::semantic::{BasicBlock, Body, CallSemantic, FnBody, Terminator};
    use crate::jir::summary::{ItemClass, ItemSummary, PhysicalSummary};
    use crate::jir::types::VariantDescriptor;

    let mut shared = interns();
    let s_ok = shared.intern_str("Ok");
    let s_err = shared.intern_str("Err");
    let s_f0 = shared.intern_str("_0");
    let s_write = shared.intern_str("write_fmt");
    let t_fmt_err = TypeId(40);
    let t_fmt_res = TypeId(41);
    shared.types.insert(TypeDescriptor {
        id: t_fmt_err,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 40,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_err,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(t_fmt_err),
    });
    shared.types.insert(TypeDescriptor {
        id: t_fmt_res,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 41,
            },
            args: vec![UNIT, t_fmt_err],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ok,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: UNIT,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_err,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_fmt_err,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: Some(VariantIdx(0)),
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: JsFacts {
            is_indirect: true,
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(t_fmt_res)
        },
    });

    let shape = sentinel_result_shape(&shared.types, t_fmt_res)
        .expect("all-ZST fmt::Result must produce SentinelResultShape");
    assert_eq!(shape.ok_payload, SentinelOkPayload::Zst);
    assert_eq!(shape.err_field, None);
    assert_eq!(shape.fields(), 1);

    let shared = std::sync::Arc::new(shared);
    let write_id = item(50);
    let mut wb = FuncBuilder::new(write_id, signature(vec![U32], t_fmt_res));
    let _x = wb.param(U32, NO_ORIGIN);
    let ok_u = wb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Unit),
        UNIT,
        NO_ORIGIN,
    );
    let ok = wb.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: t_fmt_res,
            variant: 0,
            active_field: None,
            fields: vec![ok_u],
        },
        t_fmt_res,
        NO_ORIGIN,
    );
    wb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ok)));
    let write_fn = wb.finish();

    let caller_id = item(51);
    let mut cb = FuncBuilder::new(caller_id, signature(vec![U32], U32));
    let cx = cb.param(U32, NO_ORIGIN);
    let r = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: write_id,
                link_name: s_write,
            },
            args: vec![cx],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        t_fmt_res,
        NO_ORIGIN,
    );
    let d = cb.op(FuncBuilder::ENTRY, OpKind::Discriminant(r), U32, NO_ORIGIN);
    cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(d)));
    let caller_fn = cb.finish();

    let mk_item = |name: &str, id: ItemId, sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = crate::item::LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            shared.clone(),
        );
        it
    };

    let table = BTreeMap::from([
        (
            JsName::new("write_fmt".to_owned()),
            mk_item("write_fmt", write_id, write_fn.sig.clone(), false, &[]),
        ),
        (
            JsName::new("entry".to_owned()),
            mk_item(
                "entry",
                caller_id,
                caller_fn.sig.clone(),
                true,
                &["write_fmt"],
            ),
        ),
    ]);
    let funcs = BTreeMap::from([
        (JsName::new("write_fmt".to_owned()), Ok(write_fn)),
        (JsName::new("entry".to_owned()), Ok(caller_fn)),
    ]);
    let speed_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let plan = plan_excluding(&table, &funcs, &speed_opts, &BTreeSet::new());
    let sig = plan
        .call_signature(write_id)
        .expect("all-ZST fmt::Result callee must be flattened");
    assert!(sig
        .result
        .as_ref()
        .is_some_and(|r| r.sentinel() == Some(&shape)));
    assert_eq!(sig.spill, 0, "all-ZST sentinel needs zero spill registers");
    assert_eq!(
        plan.registers(),
        0,
        "plan must allocate zero spill registers"
    );
    assert_eq!(plan.sentinel_err_name().map(JsName::as_str), Some("$se"));
    let items = plan.spill_items();
    assert_eq!(items.len(), 1, "only $se token item should be synthesized");
    assert!(items[0].js.contains("const $se = {};"));
}

#[test]
fn track_b_niche_product_result_shapes_positive_and_fail_closed() {
    use crate::jir::types::VariantDescriptor;

    let mut interns = interns();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_f0 = interns.intern_str("_0");
    let t_slice_u32 = TypeId(60);
    let t_ref_slice_u32 = TypeId(61);
    let t_opt_pair = TypeId(62);
    let t_opt_slice = TypeId(63);
    let t_opt_u32 = TypeId(64);
    let t_arr9 = TypeId(65);
    let t_opt_arr9 = TypeId(66);
    let t_res_char_u8 = TypeId(67);
    let t_opt_res = TypeId(68);
    let t_c_niche = TypeId(69);

    interns.types.insert(TypeDescriptor {
        id: t_slice_u32,
        name: None,
        kind: TypeKind::Slice(U32),
        layout: LayoutFacts::unknown(false),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_slice_u32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_slice_u32,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_slice_u32,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::FatSlice),
            ..JsFacts::plain(t_ref_slice_u32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_arr9,
        name: None,
        kind: TypeKind::Array {
            element: U32,
            length: 9,
        },
        layout: LayoutFacts::sized(36, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(t_arr9)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_res_char_u8,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 67,
            },
            args: vec![U32, U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ok,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: U32,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_err,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: U32,
                            offset: 4,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: Some(VariantIdx(0)),
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(t_res_char_u8)
        },
    });
    interns.types.set_specialized_enum_repr(
        t_res_char_u8,
        SpecializedEnumRepr::IntTag { fieldless: false },
    );

    let insert_opt = |interns: &mut Interns,
                      id: TypeId,
                      payload_ty: TypeId,
                      spec: SpecializedEnumRepr,
                      abi: NominalAbi| {
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id.0 as u64,
                },
                args: vec![payload_ty],
                abi,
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
                                key: FieldKey::Name(s_f0),
                                ty: payload_ty,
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
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(id)
            },
        });
        interns.types.set_specialized_enum_repr(id, spec);
    };
    let null_niche = SpecializedEnumRepr::NullNiche {
        none_variant: VariantIdx(0),
        some_variant: VariantIdx(1),
    };
    let sentinel_niche = SpecializedEnumRepr::SentinelNiche {
        none_variant: VariantIdx(0),
        some_variant: VariantIdx(1),
        some_field: FieldIdx(0),
    };
    insert_opt(&mut interns, t_opt_pair, PAIR, null_niche, NominalAbi::Rust);
    insert_opt(
        &mut interns,
        t_opt_slice,
        t_ref_slice_u32,
        sentinel_niche,
        NominalAbi::Rust,
    );
    insert_opt(&mut interns, t_opt_u32, U32, null_niche, NominalAbi::Rust);
    insert_opt(
        &mut interns,
        t_opt_arr9,
        t_arr9,
        null_niche,
        NominalAbi::Rust,
    );
    insert_opt(
        &mut interns,
        t_opt_res,
        t_res_char_u8,
        null_niche,
        NominalAbi::Rust,
    );
    insert_opt(&mut interns, t_c_niche, PAIR, null_niche, NominalAbi::C);

    // Positive: NullNiche Option<(u32, u32)>, SentinelNiche Option<&[u32]>, NullNiche Option<Result<char, u8>>.
    let s_pair = niche_product_result_shape(&interns.types, t_opt_pair)
        .expect("Option<(u32, u32)> must accept NicheProduct");
    assert_eq!(s_pair.fields(), 2);
    let s_slice = niche_product_result_shape(&interns.types, t_opt_slice)
        .expect("Option<&[u32]> must accept NicheProduct");
    assert_eq!(s_slice.fields(), 3);
    let s_res = niche_product_result_shape(&interns.types, t_opt_res)
        .expect("Option<Result<char, u8>> must accept NicheProduct(Tagged)");
    assert_eq!(s_res.fields(), 2);
    assert!(matches!(s_res.payload, NichePayloadShape::Tagged(_)));

    // Negative / fail-closed: single-lane Option<u32>, >8 lanes Option<[u32; 9]>, C ABI, non-niche enum.
    assert_eq!(niche_product_result_shape(&interns.types, t_opt_u32), None);
    assert_eq!(niche_product_result_shape(&interns.types, t_opt_arr9), None);
    assert_eq!(niche_product_result_shape(&interns.types, t_c_niche), None);
    assert_eq!(niche_product_result_shape(&interns.types, RESULT), None);
}

#[test]
fn track_b_slice_result_mixed_escaping_threshold_zero_offset_and_invoke() {
    use crate::jir::semantic::{
        BasicBlock, Body, CallSemantic, FnBody, StandardOperation, Terminator, UnaryOp,
    };
    use crate::jir::summary::{ItemClass, ItemSummary, PhysicalSummary};

    let mut shared = interns();
    let t_slice_u32 = TypeId(70);
    let t_ref_slice = TypeId(71);
    let s_get = shared.intern_str("get_slice");
    let s_bad = shared.intern_str("get_slice_esc");
    shared.types.insert(TypeDescriptor {
        id: t_slice_u32,
        name: None,
        kind: TypeKind::Slice(U32),
        layout: LayoutFacts::unknown(false),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_slice_u32)
        },
    });
    shared.types.insert(TypeDescriptor {
        id: t_ref_slice,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_slice_u32,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::FatSlice),
            ..JsFacts::plain(t_ref_slice)
        },
    });
    let shared = std::sync::Arc::new(shared);

    // Callee 1 (`get_slice`): StandardOperation::NativeVecAsSlice returning `&[u32]`, called by
    // 1 unboxed Invoke caller + 1 escaping caller (`accepted == 1 >= rejected == 1`).
    let get_id = item(70);
    let get_fn = {
        let mut b = FuncBuilder::new(get_id, signature(vec![U32], t_ref_slice));
        let _p = b.param(U32, NO_ORIGIN);
        let sl = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Slice(Vec::new())),
            t_ref_slice,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sl)));
        b.finish()
    };

    // Callee 2 (`get_slice_esc`): called by 1 unboxed caller + 2 escaping callers (`1 < 2` => rejected).
    let bad_id = item(71);
    let bad_fn = {
        let mut b = FuncBuilder::new(bad_id, signature(vec![U32], t_ref_slice));
        let _p = b.param(U32, NO_ORIGIN);
        let sl = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Slice(Vec::new())),
            t_ref_slice,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sl)));
        b.finish()
    };

    let unboxed_caller = |id: ItemId, target: ItemId, sym: StrId, use_invoke: bool| {
        let mut b = FuncBuilder::new(id, signature(vec![U32], U32));
        let x = b.param(U32, NO_ORIGIN);
        let (sl, blk) = if use_invoke {
            let b_norm = b.block();
            let b_unw = b.block();
            let v = b.invoke_op(
                FuncBuilder::ENTRY,
                CallLikeThrowingOpKind::Call {
                    callee: RCallee::Direct {
                        item: target,
                        link_name: sym,
                    },
                    args: vec![x],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_ref_slice,
                NO_ORIGIN,
                BlockTarget::bare(b_norm),
                BlockTarget::bare(b_unw),
            );
            b.terminate(b_unw, RTerm::Throw(None));
            (v, b_norm)
        } else {
            let v = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: target,
                        link_name: sym,
                    },
                    args: vec![x],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_ref_slice,
                NO_ORIGIN,
            );
            (v, FuncBuilder::ENTRY)
        };
        let len = b.op(
            blk,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: sl,
                ty: t_ref_slice,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(blk, RTerm::Return(Some(len)));
        b.finish()
    };
    let escaping_caller = |id: ItemId, target: ItemId, sym: StrId| {
        let mut b = FuncBuilder::new(id, signature(vec![U32], t_ref_slice));
        let x = b.param(U32, NO_ORIGIN);
        let sl = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: target,
                    link_name: sym,
                },
                args: vec![x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_ref_slice,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sl)));
        b.finish()
    };

    let c1_id = item(72);
    let c2_id = item(73);
    let c3_id = item(74);
    let c4_id = item(75);
    let c5_id = item(76);
    let c1_fn = unboxed_caller(c1_id, get_id, s_get, true);
    let c2_fn = escaping_caller(c2_id, get_id, s_get);
    let c3_fn = unboxed_caller(c3_id, bad_id, s_bad, false);
    let c4_fn = escaping_caller(c4_id, bad_id, s_bad);
    let c5_fn = escaping_caller(c5_id, bad_id, s_bad);

    let mk_item = |name: &str,
                   id: ItemId,
                   sig: Signature,
                   exported: bool,
                   semantic: BodySemantic,
                   refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic,
            signature: sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = crate::item::LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            shared.clone(),
        );
        it
    };

    let table = BTreeMap::from([
        (
            JsName::new("get_slice".to_owned()),
            mk_item(
                "get_slice",
                get_id,
                get_fn.sig.clone(),
                false,
                BodySemantic::Standard(StandardOperation::NativeVecAsSlice),
                &[],
            ),
        ),
        (
            JsName::new("get_slice_esc".to_owned()),
            mk_item(
                "get_slice_esc",
                bad_id,
                bad_fn.sig.clone(),
                false,
                BodySemantic::Ordinary,
                &[],
            ),
        ),
        (
            JsName::new("c1".to_owned()),
            mk_item(
                "c1",
                c1_id,
                c1_fn.sig.clone(),
                true,
                BodySemantic::Ordinary,
                &["get_slice"],
            ),
        ),
        (
            JsName::new("c2".to_owned()),
            mk_item(
                "c2",
                c2_id,
                c2_fn.sig.clone(),
                true,
                BodySemantic::Ordinary,
                &["get_slice"],
            ),
        ),
        (
            JsName::new("c3".to_owned()),
            mk_item(
                "c3",
                c3_id,
                c3_fn.sig.clone(),
                true,
                BodySemantic::Ordinary,
                &["get_slice_esc"],
            ),
        ),
        (
            JsName::new("c4".to_owned()),
            mk_item(
                "c4",
                c4_id,
                c4_fn.sig.clone(),
                true,
                BodySemantic::Ordinary,
                &["get_slice_esc"],
            ),
        ),
        (
            JsName::new("c5".to_owned()),
            mk_item(
                "c5",
                c5_id,
                c5_fn.sig.clone(),
                true,
                BodySemantic::Ordinary,
                &["get_slice_esc"],
            ),
        ),
    ]);
    let funcs = BTreeMap::from([
        (JsName::new("get_slice".to_owned()), Ok(get_fn)),
        (JsName::new("get_slice_esc".to_owned()), Ok(bad_fn)),
        (JsName::new("c1".to_owned()), Ok(c1_fn)),
        (JsName::new("c2".to_owned()), Ok(c2_fn)),
        (JsName::new("c3".to_owned()), Ok(c3_fn)),
        (JsName::new("c4".to_owned()), Ok(c4_fn)),
        (JsName::new("c5".to_owned()), Ok(c5_fn)),
    ]);
    let speed_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let plan = plan_excluding(&table, &funcs, &speed_opts, &BTreeSet::new());

    let sig = plan
        .call_signature(get_id)
        .expect("get_slice (1 unboxed Invoke + 1 escaping) must flatten");
    let res = sig.result.as_ref().expect("slice result");
    assert!(
        res.is_slice(),
        "expected FlatResultKind::Slice, got {res:?}"
    );
    assert!(
        res.is_off_zero_slice(),
        "NativeVecAsSlice must narrow to zero_offset = true (2 lanes)"
    );
    assert_eq!(res.fields(), 2);
    assert_eq!(sig.spill, 1);

    // Negative: `get_slice_esc` has 1 unboxed vs 2 escaping -> rejected.
    assert!(
        plan.call_signature(bad_id).is_none(),
        "slice result with accepted < rejected must fail closed"
    );
}

#[test]
fn track_b_relaxed_slice_param_and_per_field_mut_ref_written_mask() {
    use crate::analysis::param_use::{self, ParamKind};
    use crate::jir::semantic::{BasicBlock, Body, CallSemantic, FnBody, Terminator};
    use crate::jir::summary::{ItemClass, ItemSummary, PhysicalSummary};

    let mut shared = interns();
    let t_slice_u32 = TypeId(80);
    let t_ref_slice = TypeId(81);
    let t_raw_slice = TypeId(82);
    let t_raw_u32 = TypeId(83);
    let t_wrap = TypeId(84);
    let t_state = TypeId(85);
    let t_mut_state = TypeId(86);
    let s_inner = shared.intern_str("inner");
    let s_bytes = shared.intern_str("bytes");
    let s_pos = shared.intern_str("pos");
    let s_step = shared.intern_str("step_state");
    let s_fwd = shared.intern_str("fwd_state");

    let mk_ptr = |id: TypeId, kind: TypeKind, form: PointerForm| TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(
            if form == PointerForm::FatSlice { 8 } else { 4 },
            std::num::NonZeroU64::new(4).unwrap(),
        ),
        js: JsFacts {
            shape: JsShape::Pointer(form),
            ..JsFacts::plain(id)
        },
    };
    shared.types.insert(TypeDescriptor {
        id: t_slice_u32,
        name: None,
        kind: TypeKind::Slice(U32),
        layout: LayoutFacts::unknown(false),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_slice_u32)
        },
    });
    shared.types.insert(mk_ptr(
        t_ref_slice,
        TypeKind::Reference {
            pointee: t_slice_u32,
            mutable: false,
        },
        PointerForm::FatSlice,
    ));
    shared.types.insert(mk_ptr(
        t_raw_slice,
        TypeKind::RawPointer {
            pointee: t_slice_u32,
            mutable: false,
        },
        PointerForm::FatSlice,
    ));
    shared.types.insert(mk_ptr(
        t_raw_u32,
        TypeKind::RawPointer {
            pointee: U32,
            mutable: false,
        },
        PointerForm::Slot,
    ));
    shared.types.insert(TypeDescriptor {
        id: t_wrap,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 84,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_inner,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_inner),
                    ty: t_ref_slice,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_wrap)
        },
    });
    // `State { bytes: &[u32], pos: u32 }` — deliberately omit `&mut &[u32]` from `TypeTable`
    // while keeping `REF_U32 = &mut u32` so only field 1 has a `store_view_ty`.
    shared.types.insert(TypeDescriptor {
        id: t_state,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 85,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_bytes,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_bytes),
                        ty: t_ref_slice,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_pos),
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
            needs_clone: true,
            ..JsFacts::plain(t_state)
        },
    });
    shared.types.insert(TypeDescriptor {
        id: t_mut_state,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_state,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(t_mut_state)
        },
    });

    // 1. Positive relaxed slice param: loop-carried block param + Cast(PtrToPtr) + non-escaping Aggregate.
    let f_slice_ok = {
        let mut b = FuncBuilder::new(item(80), signature(vec![t_ref_slice], U32));
        let p = b.param(t_ref_slice, NO_ORIGIN);
        let b_loop = b.block();
        let lp = b.block_param(b_loop, t_ref_slice, NO_ORIGIN);
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(b_loop, vec![p])),
        );
        let raw_sl = b.op(
            b_loop,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: lp,
                from: t_ref_slice,
                to: t_raw_slice,
            },
            t_raw_slice,
            NO_ORIGIN,
        );
        let _elem_ptr = b.op(
            b_loop,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_sl,
                from: t_raw_slice,
                to: t_raw_u32,
            },
            t_raw_u32,
            NO_ORIGIN,
        );
        let wrap = b.op(
            b_loop,
            OpKind::Aggregate {
                ty: t_wrap,
                variant: 0,
                active_field: None,
                fields: vec![lp],
            },
            t_wrap,
            NO_ORIGIN,
        );
        let unwrapped = b.op(
            b_loop,
            OpKind::Field {
                base: wrap,
                variant: None,
                field: 0,
            },
            t_ref_slice,
            NO_ORIGIN,
        );
        let len = b.op(
            b_loop,
            OpKind::Unary {
                op: crate::jir::semantic::UnaryOp::PtrMetadata,
                v: unwrapped,
                ty: t_ref_slice,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(b_loop, RTerm::Return(Some(len)));
        b.finish()
    };
    let u_ok = param_use::summarize(&f_slice_ok, &shared.types, &[Some(ParamKind::Slice)]);
    assert!(
        !u_ok[0].is_escaping(),
        "loop-carried Cast + non-escaping Aggregate must not escape slice param"
    );

    // 2. Negative fail-closed slice param: returning local Aggregate holding slice MUST escape.
    let f_slice_esc = {
        let mut b = FuncBuilder::new(item(81), signature(vec![t_ref_slice], t_wrap));
        let p = b.param(t_ref_slice, NO_ORIGIN);
        let wrap = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t_wrap,
                variant: 0,
                active_field: None,
                fields: vec![p],
            },
            t_wrap,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(wrap)));
        b.finish()
    };
    let u_esc = param_use::summarize(&f_slice_esc, &shared.types, &[Some(ParamKind::Slice)]);
    assert!(
        u_esc[0].is_escaping(),
        "escaping local Aggregate holding slice must fail closed"
    );

    // 3. Per-field `&mut State` written_mask: `step_state` reads `bytes` (field 0) and writes ONLY
    //    `pos` (field 1); `fwd_state` forwards `&mut State` to `step_state` and inherits mask `0b10`.
    let step_id = item(82);
    let step_fn = {
        let mut b = FuncBuilder::new(step_id, signature(vec![t_mut_state], U32));
        let st = b.param(t_mut_state, NO_ORIGIN);
        let v_bytes = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(st),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t_ref_slice,
                    },
                ],
                mutable: false,
            },
            t_ref_slice,
            NO_ORIGIN,
        );
        let sl = b.op(
            FuncBuilder::ENTRY,
            OpKind::Deref(v_bytes),
            t_ref_slice,
            NO_ORIGIN,
        );
        let len = b.op(
            FuncBuilder::ENTRY,
            OpKind::Unary {
                op: crate::jir::semantic::UnaryOp::PtrMetadata,
                v: sl,
                ty: t_ref_slice,
            },
            U32,
            NO_ORIGIN,
        );
        let v_pos = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(st),
                path: vec![Proj::Deref, Proj::Field { field: 1, ty: U32 }],
                mutable: true,
            },
            REF_U32,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: v_pos, v: len },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(len)));
        b.finish()
    };
    let step_use = param_use::summarize(&step_fn, &shared.types, &[Some(ParamKind::ByRef)]);
    assert!(matches!(
        step_use[0],
        ParamUse::FieldOnly {
            access,
            written_fields: WrittenFields::Mask(0b10),
            ..
        } if access.is_written()
    ));

    let fwd_id = item(83);
    let fwd_fn = {
        let mut b = FuncBuilder::new(fwd_id, signature(vec![t_mut_state], U32));
        let st = b.param(t_mut_state, NO_ORIGIN);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: step_id,
                    link_name: s_step,
                },
                args: vec![st],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        b.finish()
    };
    let fwd_use = param_use::summarize(&fwd_fn, &shared.types, &[Some(ParamKind::ByRef)]);
    assert!(matches!(
        &fwd_use[0],
        ParamUse::FieldOnly {
            written_fields: WrittenFields::Mask(0),
            whole_forwards,
            ..
        } if whole_forwards.contains(&(step_id, 0))
    ));

    // Negative: whole-struct `StoreThrough` marks `written_fields = WrittenFields::All` (conservative all-fields).
    let whole_store_fn = {
        let mut b = FuncBuilder::new(item(84), signature(vec![t_mut_state, t_state], UNIT));
        let st = b.param(t_mut_state, NO_ORIGIN);
        let val = b.param(t_state, NO_ORIGIN);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: st, v: val },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        b.finish()
    };
    let whole_use = param_use::summarize(
        &whole_store_fn,
        &shared.types,
        &[Some(ParamKind::ByRef), None],
    );
    assert!(matches!(
        whole_use[0],
        ParamUse::FieldOnly {
            access,
            written_fields: WrittenFields::All,
            ..
        } if access.is_written()
    ));

    // Full planning check: both `step_state` and `fwd_state` flatten with `written_mask = 0b10`,
    // skipping field 0 (`bytes: &[u32]`) copy-back despite `&mut &[u32]` being absent from TypeTable!
    let shared = std::sync::Arc::new(shared);
    let entry_id = item(85);
    let entry_fn = {
        let mut b = FuncBuilder::new(entry_id, signature(vec![t_mut_state], U32));
        let st = b.param(t_mut_state, NO_ORIGIN);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: fwd_id,
                    link_name: s_fwd,
                },
                args: vec![st],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        b.finish()
    };
    let mk_item = |name: &str, id: ItemId, sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = crate::item::LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            shared.clone(),
        );
        it
    };
    let table = BTreeMap::from([
        (
            JsName::new("step_state".to_owned()),
            mk_item("step_state", step_id, step_fn.sig.clone(), false, &[]),
        ),
        (
            JsName::new("fwd_state".to_owned()),
            mk_item(
                "fwd_state",
                fwd_id,
                fwd_fn.sig.clone(),
                false,
                &["step_state"],
            ),
        ),
        (
            JsName::new("entry".to_owned()),
            mk_item(
                "entry",
                entry_id,
                entry_fn.sig.clone(),
                true,
                &["fwd_state"],
            ),
        ),
    ]);
    let funcs = BTreeMap::from([
        (JsName::new("step_state".to_owned()), Ok(step_fn)),
        (JsName::new("fwd_state".to_owned()), Ok(fwd_fn)),
        (JsName::new("entry".to_owned()), Ok(entry_fn)),
    ]);
    let speed_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let plan = plan_excluding(&table, &funcs, &speed_opts, &BTreeSet::new());
    for (label, id) in [("step_state", step_id), ("fwd_state", fwd_id)] {
        let sig = plan
            .call_signature(id)
            .unwrap_or_else(|| panic!("{label} must flatten with partial written_mask"));
        let param = sig.params[0].as_ref().expect("flat param 0");
        assert!(
            matches!(
                param.kind,
                FlatParamKind::Aggregate {
                    access: ParamAccess::MutRef { written_mask: 0b10 },
                    ..
                }
            ),
            "{label} expected written_mask = 0b10, got {param:?}"
        );
        assert_eq!(
            sig.spill, 1,
            "{label} needs only 1 spill for field 1 (field 0 skipped)"
        );
    }
}

#[test]
fn track_b_tagged_shape_extends_to_six_variants_with_slot_reuse_and_rejects_seven() {
    use crate::jir::types::VariantDescriptor;

    let mut interns = interns();
    let mk_enum = |interns: &mut Interns, id: TypeId, variant_count: usize| {
        let mut variants = Vec::with_capacity(variant_count);
        for i in 0..variant_count {
            let vname = interns.intern_str(&format!("V{i}"));
            let kname = interns.intern_str(&format!("f{i}"));
            let fields = if i < 4 {
                IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(kname),
                    ty: U32,
                    offset: 4,
                }])
            } else {
                IndexVec::new()
            };
            variants.push(VariantDescriptor {
                name: vname,
                fields,
                logical_discr: i as i128,
            });
        }
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id.0 as u64,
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
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(id)
            },
        });
        interns
            .types
            .set_specialized_enum_repr(id, SpecializedEnumRepr::IntTag { fieldless: false });
    };

    let t_enum6 = TypeId(90);
    let t_enum7 = TypeId(91);
    mk_enum(&mut interns, t_enum6, 6);
    mk_enum(&mut interns, t_enum7, 7);

    let shape6 = super::shapes::tagged_shape(&interns.types, t_enum6)
        .expect("6-variant enum with disjoint fields must produce TaggedShape");
    assert_eq!(shape6.lanes.len(), 4);
    assert!(
        shape6.has_slot_reuse(),
        "4 disjoint single-field variants must pack into 1 shared spill slot"
    );
    assert_eq!(shape6.payload_lanes, 1);
    assert_eq!(shape6.fields(), 2);

    assert_eq!(
        super::shapes::tagged_shape(&interns.types, t_enum7),
        None,
        "7-variant enum must fail closed"
    );
}

#[test]
fn v9_audit_opaque_native_types_and_merged_tagged_lane_object_flag() {
    use crate::jir::types::{IntFacts, JsFacts, VariantDescriptor};

    let mut interns = Interns::new();
    let t_u32 = TypeId(10);
    let t_str_obj = TypeId(11);
    let t_res = TypeId(12);
    let t_opt_res = TypeId(13);
    let t_hashmap = TypeId(14);
    let t_opt_hashmap = TypeId(15);
    let t_map_iter = TypeId(16);

    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");

    let mk_base_facts = |id: TypeId, is_indirect: bool| JsFacts {
        is_indirect,
        ..JsFacts::plain(id)
    };

    let mut u32_d = TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_base_facts(t_u32, false),
    };
    u32_d.js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(u32_d);

    let obj_d = TypeDescriptor {
        id: t_str_obj,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 111,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    boundary_kind: StructBoundaryKind::String,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(DropKind::Structural),
        js: mk_base_facts(t_str_obj, true),
    };
    interns.types.insert(obj_d);

    // `Result<u32, String>` where Ok(u32) comes before Err(String) on shared FieldKey `_0`.
    let mut res_d = TypeDescriptor {
        id: t_res,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 112,
            },
            args: vec![t_u32, t_str_obj],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ok,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_err,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_str_obj,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: Some(VariantIdx(0)),
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(DropKind::Structural),
        js: mk_base_facts(t_res, true),
    };
    res_d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(res_d);
    interns
        .types
        .set_specialized_enum_repr(t_res, SpecializedEnumRepr::IntTag { fieldless: false });

    let mut opt_res_d = TypeDescriptor {
        id: t_opt_res,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 113,
            },
            args: vec![t_res],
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
                            key: FieldKey::Name(s_f0),
                            ty: t_res,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(DropKind::Structural),
        js: mk_base_facts(t_opt_res, true),
    };
    opt_res_d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt_res_d);
    interns.types.set_specialized_enum_repr(
        t_opt_res,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    let shape = niche_product_result_shape(&interns.types, t_opt_res)
        .expect("Option<Result<u32, String>> must produce NicheProduct(Tagged)");
    let flags =
        crate::lower::js::value::niche_payload_lane_may_hold_object(&interns.types, &shape.payload);
    assert_eq!(
        flags,
        vec![false, true],
        "merged Ok(u32)/Err(String) lane must report may_hold_object=true to prevent spill GC leak"
    );

    // `StdHashMap` with `candidate == None` and `boundary_kind == StdHashMap` must NOT expand in
    // `Option<StdHashMap>`.
    let hm_d = TypeDescriptor {
        id: t_hashmap,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 114,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_u32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_ok),
                        ty: t_u32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(DropKind::Structural),
        js: mk_base_facts(t_hashmap, true),
    };
    interns.types.insert(hm_d);

    let mut opt_hm_d = TypeDescriptor {
        id: t_opt_hashmap,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 115,
            },
            args: vec![t_hashmap],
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
                            key: FieldKey::Name(s_f0),
                            ty: t_hashmap,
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
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(DropKind::Structural),
        js: mk_base_facts(t_opt_hashmap, true),
    };
    opt_hm_d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt_hm_d);
    interns.types.set_specialized_enum_repr(
        t_opt_hashmap,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    assert_eq!(
        niche_product_result_shape(&interns.types, t_opt_hashmap),
        None,
        "Option<StdHashMap> must never expand HashMap's internal Rust fields"
    );

    // A special-repr container (`needs_drop == false`, `candidate == BTreeMap`) must never expand
    // in `product_node`.
    let iter_d = TypeDescriptor {
        id: t_map_iter,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 116,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_u32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_ok),
                        ty: t_u32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::BTreeMap(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: mk_base_facts(t_map_iter, true),
    };
    interns.types.insert(iter_d);

    assert_eq!(
        product_node(&interns.types, t_map_iter, 0),
        None,
        "special-repr BTreeMap must never expand baseline fields in product_node"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies bstr_abi consistency fixpoint prunes parameters whose byte-view survival depends on an unmatched call to a cloned ByteStr callee"
)]
fn bstr_abi_prunes_param_dependent_on_unmatched_cloned_callee_site() {
    use crate::jir::semantic::{BasicBlock, BinaryOp, CallSemantic, Terminator};
    use crate::jir::types::{IntFacts, IntWidth};
    use crate::jir::{Body, FnBody, ItemSummary, PhysicalSummary};
    use crate::plan::bstr_abi::{self, BstrAugmentCx};
    use crate::plan::names::NamePool;

    let mut interns = Interns::default();
    let s_two_arg = interns.intern_str("two_arg");
    let s_wrapper = interns.intern_str("wrapper");
    let s_lit = interns.intern_str("note");

    let t_u8 = TypeId(10);
    let t_usize = TypeId(11);
    let t_slice_u8 = TypeId(12);
    let t_ref_slice_u8 = TypeId(13);
    let t_str = TypeId(14);
    let t_ref_str = TypeId(15);
    let t_ref_u8 = TypeId(16);

    interns.types.insert(TypeDescriptor {
        id: t_u8,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            byte_element: true,
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W8,
            }),
            ..JsFacts::plain(t_u8)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_usize,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(t_usize)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_slice_u8,
        name: None,
        kind: TypeKind::Slice(t_u8),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_slice_u8)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_slice_u8,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_slice_u8,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::FatSlice),
            ..JsFacts::plain(t_ref_slice_u8)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_str,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_str)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_str,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(t_ref_str)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_u8,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_u8,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(t_ref_u8)
        },
    });

    let id_two_arg = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 901,
        },
        instantiation: 0,
    };
    let id_wrapper = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 902,
        },
        instantiation: 0,
    };
    let id_entry = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 903,
        },
        instantiation: 0,
    };

    // `two_arg(a: &[u8], b: &[u8]) -> u8`: reads `a[0] + b[0]` (both params ByteStr-safe).
    let f_two_arg = {
        let mut b = FuncBuilder::new(
            id_two_arg,
            Signature {
                arguments: vec![t_ref_slice_u8, t_ref_slice_u8],
                result: t_u8,
                abi: AbiSignature::default(),
            },
        );
        let a = b.param(t_ref_slice_u8, OriginId(0));
        let b_arg = b.param(t_ref_slice_u8, OriginId(0));
        let ra = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(a),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 1,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            t_ref_u8,
            OriginId(0),
        );
        let va = b.op(FuncBuilder::ENTRY, OpKind::Deref(ra), t_u8, OriginId(0));
        let rb = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(b_arg),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 1,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            t_ref_u8,
            OriginId(0),
        );
        let vb = b.op(FuncBuilder::ENTRY, OpKind::Deref(rb), t_u8, OriginId(0));
        let sum = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: va,
                r: vb,
                ty: t_u8,
            },
            t_u8,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
        b.finish()
    };

    // `wrapper(raw: &[u8], tag: &[u8]) -> u8`: calls `two_arg(raw, tag)`.
    let f_wrapper = {
        let mut b = FuncBuilder::new(
            id_wrapper,
            Signature {
                arguments: vec![t_ref_slice_u8, t_ref_slice_u8],
                result: t_u8,
                abi: AbiSignature::default(),
            },
        );
        let raw = b.param(t_ref_slice_u8, OriginId(0));
        let tag = b.param(t_ref_slice_u8, OriginId(0));
        let res = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_two_arg,
                    link_name: s_two_arg,
                },
                args: vec![raw, tag],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u8,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
        b.finish()
    };

    // `entry(raw: &[u8]) -> u8`: calls `two_arg("note".as_bytes(), "note".as_bytes())` (matched)
    // and `wrapper(raw, "note".as_bytes())` (feeds ByteStr demand into `wrapper`'s param 1).
    let f_entry = {
        let mut b = FuncBuilder::new(
            id_entry,
            Signature {
                arguments: vec![t_ref_slice_u8],
                result: t_u8,
                abi: AbiSignature::default(),
            },
        );
        let raw = b.param(t_ref_slice_u8, OriginId(0));
        let s1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Str(s_lit)))),
            t_ref_str,
            OriginId(0),
        );
        let bs1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: s1,
                from: t_ref_str,
                to: t_ref_slice_u8,
            },
            t_ref_slice_u8,
            OriginId(0),
        );
        let r1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_two_arg,
                    link_name: s_two_arg,
                },
                args: vec![bs1, bs1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u8,
            OriginId(0),
        );
        let s2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Str(s_lit)))),
            t_ref_str,
            OriginId(0),
        );
        let bs2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: s2,
                from: t_ref_str,
                to: t_ref_slice_u8,
            },
            t_ref_slice_u8,
            OriginId(0),
        );
        let r2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_wrapper,
                    link_name: s_wrapper,
                },
                args: vec![raw, bs2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u8,
            OriginId(0),
        );
        let out = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: r1,
                r: r2,
                ty: t_u8,
            },
            t_u8,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        b.finish()
    };

    let shared = std::sync::Arc::new(interns);
    let mk_item = |name: &str, id: ItemId, sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = crate::item::LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            shared.clone(),
        );
        it
    };

    let mut table = BTreeMap::new();
    table.insert(
        JsName::new("two_arg".to_owned()),
        mk_item("two_arg", id_two_arg, f_two_arg.sig.clone(), false, &[]),
    );
    table.insert(
        JsName::new("wrapper".to_owned()),
        mk_item(
            "wrapper",
            id_wrapper,
            f_wrapper.sig.clone(),
            false,
            &["two_arg"],
        ),
    );
    table.insert(
        JsName::new("entry".to_owned()),
        mk_item(
            "entry",
            id_entry,
            f_entry.sig.clone(),
            true,
            &["two_arg", "wrapper"],
        ),
    );

    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::new("two_arg".to_owned()), Ok(f_two_arg));
    funcs.insert(JsName::new("wrapper".to_owned()), Ok(f_wrapper));
    funcs.insert(JsName::new("entry".to_owned()), Ok(f_entry));

    let opts = crate::opts::Opts::default().with_optimized();
    let empty_ids = BTreeSet::new();
    let mut pool = NamePool::from_table(&table);
    let mut planned = PlannedAbi::default();
    bstr_abi::augment_plan(
        BstrAugmentCx {
            table: &table,
            funcs: &funcs,
            opts: &opts,
            excluded: &empty_ids,
            ineligible: &empty_ids,
            pinned_by_tracked_caller: &empty_ids,
            fat_str: false,
            host_str: bstr_abi::HostStrMask::None,
        },
        &mut pool,
        &mut planned,
    );

    assert!(
        planned.flat_map().get(&id_wrapper).is_none(),
        "wrapper must not keep ByteStrParam when its call to cloned two_arg is unmatched"
    );
    assert!(
        planned
            .flat_map()
            .values()
            .any(|sig| sig.byte_str_jir_positions().len() == 2),
        "two_arg should still receive a ByteStr clone for entry's matched site"
    );
}

#[test]
fn slice_sort_and_nested_readonly_closure_flatten_and_eliminate_cell_boxing() {
    use crate::jir::semantic::{BasicBlock, CallSemantic, StandardOperation, Terminator};
    use crate::jir::types::{FieldDescriptor, FieldKey, IntFacts, JsFacts, PointerForm};
    use crate::jir::{Body, FnBody, ItemSummary, PhysicalSummary};
    use crate::opt::partial_escape;

    const O: OriginId = OriginId(0);
    const T_UNIT: TypeId = TypeId(1);
    const T_BOOL: TypeId = TypeId(2);
    const T_U32: TypeId = TypeId(3);
    const T_REF_BOOL: TypeId = TypeId(4);
    const T_REF_U32: TypeId = TypeId(5);
    const T_INNER_CLOS: TypeId = TypeId(6);
    const T_OUTER_CLOS: TypeId = TypeId(7);
    const T_MUT_OUTER: TypeId = TypeId(8);
    const T_SLICE_U32: TypeId = TypeId(9);
    const T_MUT_SLICE_U32: TypeId = TypeId(10);

    let plain_js = |id: TypeId, is_indirect: bool, ptr: Option<PointerForm>| JsFacts {
        is_indirect,
        needs_clone: is_indirect,
        shape: ptr.map_or(JsShape::Plain, JsShape::Pointer),
        ..JsFacts::plain(id)
    };
    let mut interns = Interns::new();
    let s_sort = interns.intern_str("sort_fn");
    let s_cmp = interns.intern_str("cmp_fn");
    let s_path = interns.intern_str("sort_test.rs");
    interns.intern_type(TypeDescriptor {
        id: T_UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: plain_js(T_UNIT, false, None),
    });
    interns.intern_type(TypeDescriptor {
        id: T_BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: plain_js(T_BOOL, false, None),
    });
    interns.intern_type(TypeDescriptor {
        id: T_U32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..plain_js(T_U32, false, None)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: T_REF_BOOL,
        name: None,
        kind: TypeKind::Reference {
            pointee: T_BOOL,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(T_REF_BOOL, false, Some(PointerForm::Slot)),
    });
    interns.intern_type(TypeDescriptor {
        id: T_REF_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: T_U32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(T_REF_U32, false, Some(PointerForm::Slot)),
    });
    interns.intern_type(TypeDescriptor {
        id: T_INNER_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 710,
            },
            upvars: vec![T_REF_BOOL, T_U32],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::PositionalFields(IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: T_REF_BOOL,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: T_U32,
                    offset: 4,
                },
            ])),
            ..plain_js(T_INNER_CLOS, true, None)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: T_OUTER_CLOS,
        name: None,
        kind: TypeKind::Closure {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 711,
            },
            upvars: vec![T_INNER_CLOS],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: T_INNER_CLOS,
                offset: 0,
            }])),
            ..plain_js(T_OUTER_CLOS, true, None)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: T_MUT_OUTER,
        name: None,
        kind: TypeKind::Reference {
            pointee: T_OUTER_CLOS,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(T_MUT_OUTER, false, Some(PointerForm::Thin)),
    });
    interns.intern_type(TypeDescriptor {
        id: T_SLICE_U32,
        name: None,
        kind: TypeKind::Slice(T_U32),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(T_SLICE_U32, false, None),
    });
    interns.intern_type(TypeDescriptor {
        id: T_MUT_SLICE_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: T_SLICE_U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_js(T_MUT_SLICE_U32, false, Some(PointerForm::FatSlice)),
    });

    let id_cmp = item(701);
    let id_sort = item(702);
    let id_caller = item(703);

    // 1. `cmp_fn(is_less: &mut OuterClosure, a: &u32, b: &u32) -> bool` (`SliceSortCmp`)
    let mut b_cmp = FuncBuilder::new(
        id_cmp,
        Signature {
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
            arguments: vec![T_MUT_OUTER, T_REF_U32, T_REF_U32],
            result: T_BOOL,
        },
    );
    let ce = FuncBuilder::ENTRY;
    let p_clos = b_cmp.param(T_MUT_OUTER, O);
    let p_a = b_cmp.param(T_REF_U32, O);
    let p_b = b_cmp.param(T_REF_U32, O);
    let outer_v = b_cmp.op(ce, OpKind::Deref(p_clos), T_OUTER_CLOS, O);
    let inner_v = b_cmp.op(
        ce,
        OpKind::Field {
            base: outer_v,
            variant: None,
            field: 0,
        },
        T_INNER_CLOS,
        O,
    );
    let desc_ref = b_cmp.op(
        ce,
        OpKind::Field {
            base: inner_v,
            variant: None,
            field: 0,
        },
        T_REF_BOOL,
        O,
    );
    let desc_val = b_cmp.op(ce, OpKind::Deref(desc_ref), T_BOOL, O);
    let _k = b_cmp.op(
        ce,
        OpKind::Field {
            base: inner_v,
            variant: None,
            field: 1,
        },
        T_U32,
        O,
    );
    let _va = b_cmp.op(ce, OpKind::Deref(p_a), T_U32, O);
    let _vb = b_cmp.op(ce, OpKind::Deref(p_b), T_U32, O);
    b_cmp.terminate(ce, RTerm::Return(Some(desc_val)));
    let f_cmp = b_cmp.finish();
    f_cmp.verify(&interns.types).expect("cmp verifies");

    // 2. `sort_fn(v: &mut [u32], is_less: &mut OuterClosure)` (`SliceSort`)
    let mut b_sort = FuncBuilder::new(
        id_sort,
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![T_MUT_SLICE_U32, T_MUT_OUTER],
            result: T_UNIT,
        },
    );
    let se = FuncBuilder::ENTRY;
    let _sv = b_sort.param(T_MUT_SLICE_U32, O);
    let s_clos = b_sort.param(T_MUT_OUTER, O);
    let sc0 = b_sort.cell(T_U32, true, O);
    b_sort.effect(se, OpKind::CellAlloc(sc0), O);
    let z = b_sort.op(
        se,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        T_U32,
        O,
    );
    b_sort.effect(se, OpKind::CellStore { cell: sc0, v: z }, O);
    let r_elem = b_sort.op(
        se,
        OpKind::BorrowView {
            root: Root::Cell(sc0),
            path: Vec::new(),
            mutable: false,
        },
        T_REF_U32,
        O,
    );
    let _cmp_res = b_sort.op(
        se,
        OpKind::Call {
            callee: RCallee::Direct {
                item: id_cmp,
                link_name: s_cmp,
            },
            args: vec![s_clos, r_elem, r_elem],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::SliceSortCmp),
        },
        T_BOOL,
        O,
    );
    b_sort.terminate(se, RTerm::Return(None));
    let f_sort = b_sort.finish();
    f_sort.verify(&interns.types).expect("sort verifies");

    // 3. `caller(v: &mut [u32], desc: bool, key: u32)` allocates cell for `desc` (`&desc`), builds
    //    `OuterClosure(InnerClosure(&desc, key))`, calls `sort_fn(v, &mut outer)`.
    let mut b_caller = FuncBuilder::new(
        id_caller,
        Signature {
            abi: AbiSignature {
                parameters: 3,
                ..AbiSignature::default()
            },
            arguments: vec![T_MUT_SLICE_U32, T_BOOL, T_U32],
            result: T_UNIT,
        },
    );
    let ke = FuncBuilder::ENTRY;
    let k_slice = b_caller.param(T_MUT_SLICE_U32, O);
    let k_desc = b_caller.param(T_BOOL, O);
    let k_key = b_caller.param(T_U32, O);
    let desc_cell = b_caller.cell(T_BOOL, true, O);
    b_caller.effect(ke, OpKind::CellAlloc(desc_cell), O);
    b_caller.effect(
        ke,
        OpKind::CellStore {
            cell: desc_cell,
            v: k_desc,
        },
        O,
    );
    let r_desc = b_caller.op(
        ke,
        OpKind::BorrowView {
            root: Root::Cell(desc_cell),
            path: Vec::new(),
            mutable: false,
        },
        T_REF_BOOL,
        O,
    );
    let inner = b_caller.op(
        ke,
        OpKind::Aggregate {
            ty: T_INNER_CLOS,
            variant: 0,
            active_field: None,
            fields: vec![r_desc, k_key],
        },
        T_INNER_CLOS,
        O,
    );
    let outer = b_caller.op(
        ke,
        OpKind::Aggregate {
            ty: T_OUTER_CLOS,
            variant: 0,
            active_field: None,
            fields: vec![inner],
        },
        T_OUTER_CLOS,
        O,
    );
    let r_outer = b_caller.op(
        ke,
        OpKind::BorrowView {
            root: Root::Value(outer),
            path: Vec::new(),
            mutable: true,
        },
        T_MUT_OUTER,
        O,
    );
    b_caller.effect(
        ke,
        OpKind::Call {
            callee: RCallee::Direct {
                item: id_sort,
                link_name: s_sort,
            },
            args: vec![k_slice, r_outer],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::SliceSort),
        },
        O,
    );
    b_caller.terminate(ke, RTerm::Return(None));
    let mut f_caller = b_caller.finish();
    f_caller.verify(&interns.types).expect("caller verifies");

    let shared = std::sync::Arc::new(interns);
    let mk_sort_item = |name: &str,
                        id: ItemId,
                        sig: Signature,
                        semantic: BodySemantic,
                        exported: bool,
                        refs: &[&str]|
     -> LinkItem {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic,
            signature: sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = crate::item::LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(s_path),
            shared.clone(),
        );
        it
    };

    let mut table = BTreeMap::new();
    table.insert(
        JsName::new("cmp_fn".to_owned()),
        mk_sort_item(
            "cmp_fn",
            id_cmp,
            f_cmp.sig.clone(),
            BodySemantic::Standard(StandardOperation::SliceSortCmp),
            false,
            &[],
        ),
    );
    table.insert(
        JsName::new("sort_fn".to_owned()),
        mk_sort_item(
            "sort_fn",
            id_sort,
            f_sort.sig.clone(),
            BodySemantic::Standard(StandardOperation::SliceSort),
            false,
            &["cmp_fn"],
        ),
    );
    table.insert(
        JsName::new("caller".to_owned()),
        mk_sort_item(
            "caller",
            id_caller,
            f_caller.sig.clone(),
            BodySemantic::Ordinary,
            true,
            &["sort_fn"],
        ),
    );

    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::new("cmp_fn".to_owned()), Ok(f_cmp.clone()));
    funcs.insert(JsName::new("sort_fn".to_owned()), Ok(f_sort.clone()));
    funcs.insert(JsName::new("caller".to_owned()), Ok(f_caller.clone()));

    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_flat_abi(true);
    let planned = plan_excluding(&table, &funcs, &opts, &BTreeSet::new());

    // Both `sort_fn` (param 1) and `cmp_fn` (param 0) must flatten with matching `ClosureFlat`,
    // leaving `sort_fn` param 0 (`&mut [u32]`) and `cmp_fn` params 1..=2 (`&u32`, `&u32`) untouched.
    let sort_sig = planned
        .call_signature(id_sort)
        .expect("SliceSort comparator param 1 must flatten");
    assert!(sort_sig.params[0].is_none());
    assert!(
        sort_sig.params[1]
            .as_ref()
            .is_some_and(FlatParam::is_closure_flat),
        "expected ClosureFlat on SliceSort param 1, got {:?}",
        sort_sig.params[1]
    );
    let cmp_sig = planned
        .call_signature(id_cmp)
        .expect("SliceSortCmp capture param 0 must flatten");
    assert_eq!(cmp_sig.params[0], sort_sig.params[1]);
    assert!(
        matches!(
            cmp_sig.params[1],
            Some(FlatParam {
                kind: FlatParamKind::ScalarRef {
                    access: super::shapes::ScalarRefAccess::Shared
                },
                ..
            })
        ) && cmp_sig.params[1] == cmp_sig.params[2],
        "expected shared ScalarRef on SliceSortCmp (&u32, &u32) element params, got {:?}",
        &cmp_sig.params[1..=2]
    );

    // Rewrite caller, sort, and cmp, verify JIR, then optimize caller and confirm `desc_cell` unboxes!
    let mut f_cmp_rw = f_cmp;
    rewrite_callee(&mut f_cmp_rw, cmp_sig);
    f_cmp_rw.verify(&shared.types).expect("cmp_rw verifies");
    assert_eq!(f_cmp_rw.params().len(), 4, "2 flat capture lanes + a + b");

    let mut f_sort_rw = f_sort;
    rewrite_callee(&mut f_sort_rw, sort_sig);
    rewrite_calls(&mut f_sort_rw, &planned, Some(&shared.types));
    f_sort_rw.verify(&shared.types).expect("sort_rw verifies");
    assert_eq!(f_sort_rw.params().len(), 3, "slice + 2 flat capture lanes");

    rewrite_calls(&mut f_caller, &planned, Some(&shared.types));
    f_caller.verify(&shared.types).expect("caller_rw verifies");
    let mut opt_stats = crate::opt::OptStats::default();
    crate::opt::optimize(&mut f_caller, &shared.types, &shared, &opts, &mut opt_stats)
        .expect("caller optimizes cleanly");
    f_caller.verify(&shared.types).expect("caller_opt verifies");
    let _ = partial_escape::unbox_cells(&mut f_caller, &shared.types);
    assert!(
        f_caller.cells.iter().all(|c| !c.boxed),
        "caller `desc_cell` must completely unbox with zero `[{{$b, $o}}]` allocation"
    );
}

#[test]
fn pre_abi_param_index_maps_unsplit_and_by_value_lanes_and_fails_closed_on_by_ref() {
    use super::shapes::{
        ByteStrParam, ClosureNode, FlatParam, FlatParamKind, FlatSig, ParamAccess, ScalarRefAccess,
    };

    let t = TypeId(1);
    let sig = FlatSig {
        params: vec![
            // orig 0: by-value Aggregate (2 lanes -> post 0, 1) => Some(0)
            Some(FlatParam {
                ty: t,
                kind: FlatParamKind::Aggregate {
                    field_tys: vec![t, t],
                    passed: vec![0, 1],
                    access: ParamAccess::ByValue,
                },
            }),
            // orig 1: unflattened None (1 lane -> post 2) => Some(1)
            None,
            // orig 2: by-ref Aggregate (2 lanes -> post 3, 4) => None (fail closed!)
            Some(FlatParam {
                ty: t,
                kind: FlatParamKind::Aggregate {
                    field_tys: vec![t, t],
                    passed: vec![0, 1],
                    access: ParamAccess::MutRef { written_mask: 1 },
                },
            }),
            // orig 3: Slice (1 JIR lane -> post 5) => Some(3)
            Some(FlatParam::slice(t, vec![t, t, t])),
            // orig 4: pure by-value ClosureFlat (2 lanes -> post 6, 7) => Some(4)
            Some(FlatParam {
                ty: t,
                kind: FlatParamKind::ClosureFlat {
                    node: ClosureNode::Closure {
                        ty: t,
                        by_ref: None,
                        upvars: vec![ClosureNode::Value { ty: t }, ClosureNode::Value { ty: t }],
                    },
                    lanes: vec![t, t],
                    i64_pair_lanes: 0,
                },
            }),
            // orig 5: ClosureFlat containing ScalarRef (1 lane -> post 8) => None (fail closed!)
            Some(FlatParam {
                ty: t,
                kind: FlatParamKind::ClosureFlat {
                    node: ClosureNode::Closure {
                        ty: t,
                        by_ref: None,
                        upvars: vec![ClosureNode::ScalarRef {
                            ref_ty: t,
                            pointee_ty: t,
                        }],
                    },
                    lanes: vec![t],
                    i64_pair_lanes: 0,
                },
            }),
            // orig 6: ScalarRef (1 lane -> post 9) => None
            Some(FlatParam {
                ty: t,
                kind: FlatParamKind::ScalarRef {
                    access: ScalarRefAccess::Shared,
                },
            }),
            // orig 7: ByteStr (1 JIR lane -> post 10) => Some(7)
            Some(FlatParam {
                ty: t,
                kind: FlatParamKind::ByteStr {
                    mode: ByteStrParam::Full,
                    usize_ty: t,
                },
            }),
            // orig 8: I64Pair (1 JIR lane -> post 11) => None
            Some(FlatParam {
                ty: t,
                kind: FlatParamKind::I64Pair,
            }),
        ],
        result: None,
        spill: 0,
        returns_out_field: false,
    };

    assert_eq!(sig.pre_abi_param_index(0), Some(0));
    assert_eq!(sig.pre_abi_param_index(1), Some(0));
    assert_eq!(sig.pre_abi_param_index(2), Some(1));
    assert_eq!(sig.pre_abi_param_index(3), None);
    assert_eq!(sig.pre_abi_param_index(4), None);
    assert_eq!(sig.pre_abi_param_index(5), Some(3));
    assert_eq!(sig.pre_abi_param_index(6), Some(4));
    assert_eq!(sig.pre_abi_param_index(7), Some(4));
    assert_eq!(sig.pre_abi_param_index(8), None);
    assert_eq!(sig.pre_abi_param_index(9), None);
    assert_eq!(sig.pre_abi_param_index(10), Some(7));
    assert_eq!(sig.pre_abi_param_index(11), None);
    assert_eq!(sig.pre_abi_param_index(12), None);
}

#[test]
fn tagged_result_shape_accepts_needs_drop_up_to_eight_variants_and_rejects_nine() {
    use crate::jir::types::VariantDescriptor;

    let mut interns = interns();
    let mk_enum = |interns: &mut Interns, id: TypeId, variant_count: usize, needs_drop: bool| {
        let mut variants = Vec::with_capacity(variant_count);
        for i in 0..variant_count {
            let vname = interns.intern_str(&format!("R{i}"));
            let kname = interns.intern_str(&format!("p{i}"));
            let fields = if i < 6 {
                IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(kname),
                    ty: U32,
                    offset: 4,
                }])
            } else {
                IndexVec::new()
            };
            variants.push(VariantDescriptor {
                name: vname,
                fields,
                logical_discr: i as i128,
            });
        }
        let layout =
            LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()).with_drop(if needs_drop {
                crate::jir::types::DropKind::Structural
            } else {
                crate::jir::types::DropKind::None
            });
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id.0 as u64,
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
            layout,
            js: JsFacts {
                is_indirect: true,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(id)
            },
        });
        interns
            .types
            .set_specialized_enum_repr(id, SpecializedEnumRepr::IntTag { fieldless: false });
    };

    let t_drop8 = TypeId(95);
    let t_drop9 = TypeId(96);
    mk_enum(&mut interns, t_drop8, 8, true);
    mk_enum(&mut interns, t_drop9, 9, true);

    assert!(
        super::shapes::tagged_shape(&interns.types, t_drop8).is_none(),
        "parameter tagged_shape must keep rejecting needs_drop / >6 variants"
    );
    let res8 = super::shapes::tagged_result_shape_with_opaque(&interns.types, t_drop8, None)
        .expect("8-variant needs_drop result enum should produce TaggedShape");
    assert_eq!(res8.payload_lanes, 1);
    assert!(
        super::shapes::tagged_result_shape_with_opaque(&interns.types, t_drop9, None).is_none(),
        "9-variant result enum must remain rejected"
    );
}

#[test]
fn pillar3_by_value_ref_and_opt_ref_plan_rewrite_and_fail_closed() {
    use crate::jir::repr::{PreAbi, VerifiedFunc};
    use crate::jir::semantic::{BasicBlock, CallSemantic, Terminator};
    use crate::jir::types::{TransparentField, VariantDescriptor};
    use crate::jir::{Body, FnBody, ItemSummary, PhysicalSummary};
    use std::sync::Arc;

    let mut interns = interns();
    let ref_u32 = TypeId(120);
    let mut ref_u32_desc = descriptor(
        ref_u32,
        TypeKind::Reference {
            pointee: U32,
            mutable: false,
        },
    );
    ref_u32_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(ref_u32_desc);

    // UnsafeCell<u32> transparent wrapper: `&UnsafeCell<u32>` MUST be rejected.
    let uc_name = interns.intern_str("UnsafeCell");
    let uc_ty = TypeId(121);
    let mut uc_desc = descriptor(
        uc_ty,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 121,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: uc_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: U32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
    );
    uc_desc.name = Some(uc_name);
    uc_desc.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: U32,
    });
    uc_desc.js.peeled = U32;
    interns.types.insert(uc_desc);
    let ref_uc = TypeId(122);
    let mut ref_uc_desc = descriptor(
        ref_uc,
        TypeKind::Reference {
            pointee: uc_ty,
            mutable: false,
        },
    );
    ref_uc_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(ref_uc_desc);
    assert!(
        super::shapes::by_value_ref_result_shape(&interns.types, Some(&interns), ref_uc).is_none(),
        "&UnsafeCell<u32> must fail closed"
    );

    // Option<&u32> with NullNiche.
    let none_name = interns.intern_str("None");
    let some_name = interns.intern_str("Some");
    let f0_name = interns.intern_str("0");
    let opt_ref_u32 = TypeId(123);
    interns.types.insert(TypeDescriptor {
        id: opt_ref_u32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 123,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: none_name,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: some_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: ref_u32,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(opt_ref_u32)
        },
    });
    interns.types.set_specialized_enum_repr(
        opt_ref_u32,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    let get_ref_id = item(500);
    let get_ref_esc_id = item(501);
    let get_opt_id = item(502);
    let get_opt_esc_id = item(503);
    let caller_id = item(504);
    let get_ref_name = interns.intern_str("get_ref");
    let get_ref_esc_name = interns.intern_str("get_ref_esc");
    let get_opt_name = interns.intern_str("get_opt");
    let get_opt_esc_name = interns.intern_str("get_opt_esc");

    // fn get_ref(p: &u32) -> &u32 { p }
    let mk_ret_ref = |id: ItemId| -> Func {
        let mut b = FuncBuilder::new(id, signature(vec![ref_u32], ref_u32));
        let p = b.param(ref_u32, NO_ORIGIN);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p)));
        b.finish()
    };
    let get_ref_fn = mk_ret_ref(get_ref_id);
    let get_ref_esc_fn = mk_ret_ref(get_ref_esc_id);

    // fn get_opt(p: &u32) -> Option<&u32> { Some(p) }
    let mk_ret_opt = |id: ItemId| -> Func {
        let mut b = FuncBuilder::new(id, signature(vec![ref_u32], opt_ref_u32));
        let p = b.param(ref_u32, NO_ORIGIN);
        let some = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: opt_ref_u32,
                variant: 1,
                active_field: None,
                fields: vec![p],
            },
            opt_ref_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(some)));
        b.finish()
    };
    let get_opt_fn = mk_ret_opt(get_opt_id);
    let get_opt_esc_fn = mk_ret_opt(get_opt_esc_id);

    // Caller: derefs `get_ref` and `get_opt` (identity-free), escapes `get_ref_esc` and `get_opt_esc`
    // by returning `get_opt_esc` directly and storing `get_ref_esc` into a cell.
    let mut cb = FuncBuilder::new(caller_id, signature(vec![ref_u32], U32));
    let p = cb.param(ref_u32, NO_ORIGIN);
    let r1 = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: get_ref_id,
                link_name: get_ref_name,
            },
            args: vec![p],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        ref_u32,
        NO_ORIGIN,
    );
    let _v1 = cb.op(FuncBuilder::ENTRY, OpKind::Deref(r1), U32, NO_ORIGIN);
    let r2 = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: get_ref_esc_id,
                link_name: get_ref_esc_name,
            },
            args: vec![p],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        ref_u32,
        NO_ORIGIN,
    );
    let cell = cb.cell(ref_u32, false, NO_ORIGIN);
    cb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), NO_ORIGIN);
    cb.effect(
        FuncBuilder::ENTRY,
        OpKind::CellStore { cell, v: r2 },
        NO_ORIGIN,
    );
    let o1 = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: get_opt_id,
                link_name: get_opt_name,
            },
            args: vec![p],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        opt_ref_u32,
        NO_ORIGIN,
    );
    let _d = cb.op(FuncBuilder::ENTRY, OpKind::Discriminant(o1), U32, NO_ORIGIN);
    let u1 = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: o1,
            variant: Some(1),
            field: 0,
        },
        ref_u32,
        NO_ORIGIN,
    );
    let _v2 = cb.op(FuncBuilder::ENTRY, OpKind::Deref(u1), U32, NO_ORIGIN);
    let o2 = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: get_opt_esc_id,
                link_name: get_opt_esc_name,
            },
            args: vec![p],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        opt_ref_u32,
        NO_ORIGIN,
    );
    let _d2 = cb.op(FuncBuilder::ENTRY, OpKind::Discriminant(o2), U32, NO_ORIGIN);
    let u2 = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: o2,
            variant: Some(1),
            field: 0,
        },
        ref_u32,
        NO_ORIGIN,
    );
    cb.effect(
        FuncBuilder::ENTRY,
        OpKind::CellStore { cell, v: u2 },
        NO_ORIGIN,
    );
    cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(_v2)));
    let caller_fn = cb.finish();

    let shared = Arc::new(interns);
    let mk_item = |name: &str, id: ItemId, fn_sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: fn_sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = crate::item::LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            shared.clone(),
        );
        it
    };

    let table = BTreeMap::from([
        (
            JsName::new("get_ref".to_owned()),
            mk_item("get_ref", get_ref_id, get_ref_fn.sig.clone(), false, &[]),
        ),
        (
            JsName::new("get_ref_esc".to_owned()),
            mk_item(
                "get_ref_esc",
                get_ref_esc_id,
                get_ref_esc_fn.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::new("get_opt".to_owned()),
            mk_item("get_opt", get_opt_id, get_opt_fn.sig.clone(), false, &[]),
        ),
        (
            JsName::new("get_opt_esc".to_owned()),
            mk_item(
                "get_opt_esc",
                get_opt_esc_id,
                get_opt_esc_fn.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::new("caller".to_owned()),
            mk_item(
                "caller",
                caller_id,
                caller_fn.sig.clone(),
                true,
                &["get_ref", "get_ref_esc", "get_opt", "get_opt_esc"],
            ),
        ),
    ]);
    let funcs = BTreeMap::from([
        (JsName::new("get_ref".to_owned()), Ok(get_ref_fn)),
        (JsName::new("get_ref_esc".to_owned()), Ok(get_ref_esc_fn)),
        (JsName::new("get_opt".to_owned()), Ok(get_opt_fn)),
        (JsName::new("get_opt_esc".to_owned()), Ok(get_opt_esc_fn)),
        (JsName::new("caller".to_owned()), Ok(caller_fn)),
    ]);
    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let plan = plan_excluding(&table, &funcs, &opts, &BTreeSet::new());

    // 1. `get_ref` -> ByValueRef { pointee: U32 }, 0 spills.
    let sig_ref = plan
        .call_signature(get_ref_id)
        .expect("identity-free get_ref must flatten to ByValueRef");
    assert_eq!(
        sig_ref.result.as_ref().map(|r| &r.kind),
        Some(&FlatResultKind::ByValueRef { pointee: U32 })
    );
    assert_eq!(sig_ref.spill, 0);

    // 2. `get_ref_esc` -> rejected (stored into cell; reference identity escaped).
    assert!(
        plan.call_signature(get_ref_esc_id)
            .and_then(|s| s.result.as_ref())
            .is_none(),
        "escaping &u32 return must fail closed"
    );

    // 3. `get_opt` -> ByValueOptRef (1 lane, 0 spills).
    let sig_opt = plan
        .call_signature(get_opt_id)
        .expect("identity-free get_opt must flatten to ByValueOptRef");
    assert!(
        sig_opt
            .result
            .as_ref()
            .is_some_and(FlatResult::is_by_value_opt_ref),
        "expected ByValueOptRef, got {:?}",
        sig_opt.result
    );
    assert_eq!(sig_opt.spill, 0);

    // 4. `get_opt_esc` -> falls back cleanly to NicheProduct (does NOT fail completely!).
    let sig_opt_esc = plan
        .call_signature(get_opt_esc_id)
        .expect("escaping Option<&u32> must fall back to NicheProduct");
    assert!(
        sig_opt_esc
            .result
            .as_ref()
            .is_some_and(|r| r.niche_product().is_some()),
        "expected NicheProduct fallback, got {:?}",
        sig_opt_esc.result
    );

    // 5. Full verified SSA rewrite succeeds and removes Deref in caller for `get_ref`.
    let pre_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = funcs
        .into_iter()
        .map(|(n, r)| {
            (
                n,
                r.map(|f| {
                    f.into_verified_carriers(
                        &shared.types,
                        crate::jir::repr::CarrierPolicy::BASELINE,
                    )
                    .expect("valid PreAbi test func")
                }),
            )
        })
        .collect();
    let rewritten = plan.rewrite_verified(pre_funcs, &table);
    let rw_get_ref = rewritten
        .get(&JsName::new("get_ref".to_owned()))
        .expect("get_ref")
        .as_ref()
        .expect("rewritten get_ref verified");
    assert_eq!(
        rw_get_ref.sig.result, U32,
        "ByValueRef callee sig.result must become pointee U32"
    );
    let rw_caller = rewritten
        .get(&JsName::new("caller".to_owned()))
        .expect("caller")
        .as_ref()
        .expect("rewritten caller verified");
    // Only the `get_opt` unwrap Deref remains; the `get_ref` Deref became Copy.
    let deref_count = rw_caller.blocks[RBlockId(0)]
        .plain_ops
        .iter()
        .filter(|op| matches!(op.kind, OpKind::Deref(_)))
        .count();
    assert_eq!(deref_count, 1, "ByValueRef caller Deref must become Copy");
}

#[test]
fn multi_lane_sentinel_result_decomposes_small_enum_and_product_ok_payloads() {
    use super::shapes::{flat_result_with_opaque, sentinel_result_shape_with_opaque};
    use crate::jir::types::VariantDescriptor;

    let mut interns = interns();
    let s_js = interns.intern_str("Js");
    let s_expref = interns.intern_str("Expref");
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");

    // 1. Small 2-variant tagged enum `EvalVal = Js(u32) | Expref(u32)` (`IntTag`).
    let eval_val = TypeId(300);
    let mut ev_desc = descriptor(
        eval_val,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 300,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_js,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32,
                            offset: 4,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_expref,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: U32,
                            offset: 4,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
    );
    ev_desc.js.is_indirect = true;
    ev_desc.js.needs_clone = true;
    ev_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(ev_desc);
    interns
        .types
        .set_specialized_enum_repr(eval_val, SpecializedEnumRepr::IntTag { fieldless: false });

    // 2. `Result<EvalVal, u32>` with `result_ok_variant: Some(VariantIdx(0))`.
    let mk_result_ty = |id: TypeId, ok_ty: TypeId, err_ty: TypeId, hash: u64| {
        let mut d = descriptor(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: hash,
                },
                args: vec![ok_ty, err_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_ok,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: ok_ty,
                                offset: 4,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_err,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: err_ty,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: Some(VariantIdx(0)),
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
        );
        d.js.is_indirect = true;
        d.js.needs_clone = true;
        d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        d
    };

    let res_eval = TypeId(301);
    interns
        .types
        .insert(mk_result_ty(res_eval, eval_val, U32, 301));
    interns
        .types
        .set_specialized_enum_repr(res_eval, SpecializedEnumRepr::IntTag { fieldless: false });

    // 3. `Result<(u32, u32), u32>` (2-lane Product) and `Result<(u32, u32, u32), u32>` (3-lane Product).
    let res_pair = TypeId(302);
    interns.types.insert(mk_result_ty(res_pair, PAIR, U32, 302));
    interns
        .types
        .set_specialized_enum_repr(res_pair, SpecializedEnumRepr::IntTag { fieldless: false });

    let triple = TypeId(303);
    let mut triple_desc = descriptor(triple, TypeKind::Tuple(vec![U32, U32, U32]));
    triple_desc.js.is_indirect = true;
    triple_desc.js.needs_clone = true;
    triple_desc.js.shape = JsShape::PositionalFields(IndexVec::from(
        (0..3)
            .map(|i| FieldDescriptor {
                key: FieldKey::Index(i),
                ty: U32,
                offset: u64::from(i) * 4,
            })
            .collect::<Vec<_>>(),
    ));
    interns.types.insert(triple_desc);

    let res_triple = TypeId(304);
    interns
        .types
        .insert(mk_result_ty(res_triple, triple, U32, 304));
    interns
        .types
        .set_specialized_enum_repr(res_triple, SpecializedEnumRepr::IntTag { fieldless: false });

    let no_opaque = BTreeSet::new();

    // `Result<EvalVal, u32>`: 2-lane Tagged `Ok`, shares `$r1` with `Err` -> only 1 spill!
    let fr_eval = flat_result_with_opaque(&interns.types, res_eval, true, Some(&no_opaque))
        .expect("Result<EvalVal, u32> must flatten to SentinelResult");
    let sh_eval = fr_eval.sentinel().expect("must be Sentinel");
    assert_eq!(sh_eval.ok_lanes(), 2);
    assert!(sh_eval.shares_err_slot());
    assert_eq!(fr_eval.fields(), 2);
    assert!(matches!(
        sh_eval.ok_payload,
        SentinelOkPayload::Multi {
            field: 0,
            payload: NichePayloadShape::Tagged(_)
        }
    ));
    assert!(!sh_eval.payload_needs_clone(&interns.types));

    // `Result<(u32, u32), u32>`: 2-lane Product `Ok`, shares `$r1` with `Err`.
    let fr_pair = flat_result_with_opaque(&interns.types, res_pair, true, Some(&no_opaque))
        .expect("Result<Pair, u32> must flatten to SentinelResult");
    let sh_pair = fr_pair.sentinel().expect("must be Sentinel");
    assert_eq!(sh_pair.ok_lanes(), 2);
    assert!(sh_pair.shares_err_slot());
    assert_eq!(fr_pair.fields(), 2);
    assert!(matches!(
        sh_pair.ok_payload,
        SentinelOkPayload::Multi {
            field: 0,
            payload: NichePayloadShape::Product(_)
        }
    ));
    assert!(!sh_pair.payload_needs_clone(&interns.types));

    // `Result<(u32, u32, u32), u32>`: 3-lane Product `Ok`, 2 spill registers (`fields() == 3`),
    // does NOT share `err_var` with `lane_vars[1]`.
    let fr_triple = flat_result_with_opaque(&interns.types, res_triple, true, Some(&no_opaque))
        .expect("Result<Triple, u32> must flatten to SentinelResult");
    let sh_triple = fr_triple.sentinel().expect("must be Sentinel");
    assert_eq!(sh_triple.ok_lanes(), 3);
    assert!(!sh_triple.shares_err_slot());
    assert_eq!(fr_triple.fields(), 3);

    // When `eval_val` is opaque (e.g. native type / forced canonical), fall back cleanly to Single!
    let opaque_eval = BTreeSet::from([eval_val]);
    let sh_opaque = sentinel_result_shape_with_opaque(&interns.types, res_eval, Some(&opaque_eval))
        .expect("opaque ok payload still flattens to Single SentinelResult");
    assert_eq!(
        sh_opaque.ok_payload,
        SentinelOkPayload::Single {
            field: 0,
            ty: eval_val
        }
    );
    assert_eq!(sh_opaque.ok_lanes(), 1);
    assert!(!sh_opaque.shares_err_slot());
    assert!(sh_opaque.payload_needs_clone(&interns.types));
}

#[test]
fn track_caller_non_tracked_callee_i64_pair_strip_disagreeing_and_closure_flat_i64_lanes() {
    use mires_object::jir::semantic::{BinaryOp, CallSemantic};
    use mires_object::jir::types::IntWidth;
    use mires_object::opts::{Opts, Profile};

    const U64: TypeId = TypeId(401);
    const CLOSURE_U64: TypeId = TypeId(402);
    const CLOSURE_U32: TypeId = TypeId(403);
    const REF_CLOSURE_U64: TypeId = TypeId(404);
    const REF_CLOSURE_U32: TypeId = TypeId(405);
    const REF_IMM_U32: TypeId = TypeId(406);
    const REF_IMM_U64: TypeId = TypeId(407);

    let mk_u64 = || {
        let mut d = descriptor(
            U64,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
        );
        d.js.is_indirect = false;
        d.js.needs_clone = false;
        d
    };

    // 1. `ClosureFlat` `i64_pair_lanes` + `FlatParam::fields()` + `FlatSig::i64_pair_jir_positions()`.
    //    `ClosureFlat` fires on read-only closures capturing an immutable `&Scalar` ref (`(&u32, u64)`).
    let mut cl_interns = interns();
    cl_interns.types.insert(mk_u64());
    let mut r_u32 = descriptor(
        REF_IMM_U32,
        TypeKind::Reference {
            pointee: U32,
            mutable: false,
        },
    );
    r_u32.js.shape = JsShape::Pointer(PointerForm::Slot);
    cl_interns.types.insert(r_u32);
    let _ = REF_IMM_U64;
    let mut cl_u64_desc = descriptor(
        CLOSURE_U64,
        TypeKind::Closure {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 901,
            },
            upvars: vec![REF_IMM_U32, U64],
            fn_pointer_shim: None,
        },
    );
    cl_u64_desc.js.is_indirect = true;
    cl_u64_desc.js.shape = JsShape::PositionalFields(IndexVec::from(vec![
        FieldDescriptor {
            key: FieldKey::Index(0),
            ty: REF_IMM_U32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Index(1),
            ty: U64,
            offset: 8,
        },
    ]));
    cl_interns.types.insert(cl_u64_desc);
    let mut cl_u32_desc = descriptor(
        CLOSURE_U32,
        TypeKind::Closure {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 902,
            },
            upvars: vec![REF_IMM_U32],
            fn_pointer_shim: None,
        },
    );
    cl_u32_desc.js.is_indirect = true;
    cl_u32_desc.js.shape = JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
        key: FieldKey::Index(0),
        ty: REF_IMM_U32,
        offset: 0,
    }]));
    cl_interns.types.insert(cl_u32_desc);
    cl_interns.types.insert(descriptor(
        REF_CLOSURE_U64,
        TypeKind::Reference {
            pointee: CLOSURE_U64,
            mutable: false,
        },
    ));
    cl_interns.types.insert(descriptor(
        REF_CLOSURE_U32,
        TypeKind::Reference {
            pointee: CLOSURE_U32,
            mutable: false,
        },
    ));

    let fp_u64 = flat_param(&cl_interns.types, REF_CLOSURE_U64, true)
        .expect("closure capturing (u32, u64) must flatten to ClosureFlat");
    assert!(
        fp_u64.has_i64_pair_lanes(),
        "ClosureFlat capturing u64 must mark i64_pair_lanes: {fp_u64:?}"
    );
    assert_eq!(fp_u64.fields(), 3, "u32 (1 lane) + u64 (2 lanes) = 3 lanes");
    let sig_cl = FlatSig {
        params: vec![None, Some(fp_u64)],
        result: None,
        spill: 0,
        returns_out_field: false,
    };
    assert_eq!(
        sig_cl.i64_pair_jir_positions(),
        vec![2],
        "param 0 is 1 lane, ClosureFlat lane 0 (u32) is pos 1, lane 1 (u64) is pos 2"
    );

    let fp_u32 = flat_param(&cl_interns.types, REF_CLOSURE_U32, true)
        .expect("closure capturing (u32,) must flatten to ClosureFlat");
    assert!(
        !fp_u32.has_i64_pair_lanes(),
        "ClosureFlat with only u32 must have i64_pair_lanes == 0: {fp_u32:?}"
    );
    assert_eq!(fp_u32.fields(), 1);

    // 2. `#[track_caller]` caller calling non-`#[track_caller]` callee with `u64` param -> ADMITTED,
    //    while `#[track_caller]` callee -> DECLINED (fail closed).
    //    Also test caller-callee aggregate disagreement stripping ONLY the disagreeing param
    //    while preserving `I64Pair` on the `u64` param!
    let callee_ok_id = item(101);
    let callee_tracked_id = item(102);
    let callee_strip_id = item(103);
    let caller_id = item(104);

    let mut base_interns = interns();
    base_interns.types.insert(mk_u64());
    let s_callee_ok = base_interns.intern_str("callee_ok");
    let s_callee_tracked = base_interns.intern_str("callee_tracked");
    let s_callee_strip = base_interns.intern_str("callee_strip");

    let f_callee_ok = {
        let mut b = FuncBuilder::new(
            callee_ok_id,
            Signature {
                arguments: vec![U64],
                result: U32,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let h = b.param(U64, NO_ORIGIN);
        let lo = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: h,
                from: U64,
                to: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(lo)));
        b.finish()
    };

    let f_callee_tracked = {
        let mut f = f_callee_ok.clone();
        f.item = callee_tracked_id;
        f.sig.abi.caller_location = true;
        f
    };

    let f_callee_strip = {
        let mut b = FuncBuilder::new(
            callee_strip_id,
            Signature {
                arguments: vec![U64, PAIR],
                result: U32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let h = b.param(U64, NO_ORIGIN);
        let p = b.param(PAIR, NO_ORIGIN);
        let lo = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: h,
                from: U64,
                to: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let f0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let sum = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: lo,
                r: f0,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
        b.finish()
    };

    // Caller with `caller_location: true` AND a disagreeing `PAIR` layout (1 field vs 2 fields)
    // so `callee_strip`'s aggregate param disagrees while `u64` agrees!
    let mut caller_interns = Interns::new();
    caller_interns.types.insert(descriptor(
        U32,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
    ));
    caller_interns.types.insert(mk_u64());
    let mut bad_pair = descriptor(PAIR, TypeKind::Tuple(vec![U32]));
    bad_pair.js.shape = JsShape::PositionalFields(IndexVec::from(vec![FieldDescriptor {
        key: FieldKey::Index(0),
        ty: U32,
        offset: 0,
    }]));
    caller_interns.types.insert(bad_pair);
    let c_s_callee_ok = caller_interns.intern_str("callee_ok");
    let c_s_callee_tracked = caller_interns.intern_str("callee_tracked");
    let c_s_callee_strip = caller_interns.intern_str("callee_strip");
    assert_eq!(
        (c_s_callee_ok, c_s_callee_tracked, c_s_callee_strip),
        (s_callee_ok, s_callee_tracked, s_callee_strip)
    );

    let f_caller = {
        let mut b = FuncBuilder::new(
            caller_id,
            Signature {
                arguments: vec![U64, PAIR],
                result: U32,
                abi: AbiSignature {
                    parameters: 2,
                    caller_location: true,
                    ..AbiSignature::default()
                },
            },
        );
        let h = b.param(U64, NO_ORIGIN);
        let p = b.param(PAIR, NO_ORIGIN);
        let c1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_ok_id,
                    link_name: s_callee_ok,
                },
                args: vec![h],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            U32,
            NO_ORIGIN,
        );
        let c2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_tracked_id,
                    link_name: s_callee_tracked,
                },
                args: vec![h],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            U32,
            NO_ORIGIN,
        );
        let c3 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_strip_id,
                    link_name: s_callee_strip,
                },
                args: vec![h, p],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            U32,
            NO_ORIGIN,
        );
        let t = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: c1,
                r: c2,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let out = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: t,
                r: c3,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        b.finish()
    };

    let mk_item_with_interns =
        |name: &str, refs: &[&str], ins: Interns, func: &Func, exported: bool| {
            let mut li = link_item(name, refs);
            if exported {
                li.linkage = Linkage::exported(name.into());
            }
            let shared = std::sync::Arc::new(ins);
            let body =
                mires_object::jir::semantic::Body::Function(mires_object::jir::semantic::FnBody {
                    item: func.item,
                    locals: IndexVec::new(),
                    blocks: IndexVec::from(vec![mires_object::jir::semantic::BasicBlock {
                        cleanup: false,
                        statements: Vec::new(),
                        terminator: mires_object::jir::semantic::Terminator::Return,
                    }]),
                    semantic: BodySemantic::Ordinary,
                    signature: func.sig.clone(),
                });
            let hash = crate::jir::summary::semantic_hash(&body, &shared);
            let physical = crate::jir::summary::PhysicalSummary::of(&body, &shared.types, hash);
            let summary = mires_object::jir::summary::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(func.item),
            )
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(li.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
            li.jir = crate::item::LinkJir::from_decoded(
                summary,
                body,
                mires_object::jir::origin::OriginTable::empty(StrId(0)),
                shared,
            );
            li
        };

    let mut table = BTreeMap::new();
    table.insert(
        JsName::new("callee_ok".to_owned()),
        mk_item_with_interns("callee_ok", &[], base_interns.clone(), &f_callee_ok, false),
    );
    table.insert(
        JsName::new("callee_tracked".to_owned()),
        mk_item_with_interns(
            "callee_tracked",
            &[],
            base_interns.clone(),
            &f_callee_tracked,
            false,
        ),
    );
    table.insert(
        JsName::new("callee_strip".to_owned()),
        mk_item_with_interns(
            "callee_strip",
            &[],
            base_interns.clone(),
            &f_callee_strip,
            false,
        ),
    );
    table.insert(
        JsName::new("caller".to_owned()),
        mk_item_with_interns(
            "caller",
            &["callee_ok", "callee_tracked", "callee_strip"],
            caller_interns,
            &f_caller,
            true,
        ),
    );

    let mut funcs: BTreeMap<JsName, Result<Func, crate::jir::decline::Decline>> = BTreeMap::new();
    funcs.insert(JsName::new("callee_ok".to_owned()), Ok(f_callee_ok));
    funcs.insert(
        JsName::new("callee_tracked".to_owned()),
        Ok(f_callee_tracked),
    );
    funcs.insert(JsName::new("callee_strip".to_owned()), Ok(f_callee_strip));
    funcs.insert(JsName::new("caller".to_owned()), Ok(f_caller));

    let opts = Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let plan = super::plan::plan_excluding(&table, &funcs, &opts, &BTreeSet::new());

    // Positive: non-`#[track_caller]` callee called from `#[track_caller]` caller IS admitted with I64Pair!
    let sig_ok = plan.call_signature(callee_ok_id).unwrap_or_else(|| {
        panic!(
            "non-track_caller callee called from track_caller caller must admit I64Pair; plan={plan:?}"
        )
    });
    assert!(
        sig_ok.params[0]
            .as_ref()
            .is_some_and(|p| matches!(p.kind, FlatParamKind::I64Pair)),
        "callee_ok param 0 must be I64Pair: {sig_ok:?}"
    );

    // Negative: `#[track_caller]` callee MUST stay declined!
    assert!(
        plan.call_signature(callee_tracked_id).is_none(),
        "#[track_caller] callee MUST fail closed and stay declined"
    );

    // Positive: disagreeing aggregate param 1 is stripped while preserving I64Pair on param 0!
    let sig_strip = plan
        .call_signature(callee_strip_id)
        .expect("callee_strip must keep I64Pair param 0 after stripping disagreeing agg param 1");
    assert!(
        sig_strip.params[0]
            .as_ref()
            .is_some_and(|p| matches!(p.kind, FlatParamKind::I64Pair)),
        "callee_strip param 0 must keep I64Pair: {sig_strip:?}"
    );
    assert!(
        sig_strip.params[1].is_none(),
        "callee_strip disagreeing aggregate param 1 must be stripped: {sig_strip:?}"
    );
}

#[test]
fn small_three_variant_enum_tagged_shape_and_unboxed_site_analysis() {
    use super::plan::tagged_result_site_unboxed_for_test;
    use super::shapes::tagged_result_shape_with_opaque;
    use crate::jir::types::VariantDescriptor;

    let mut interns = interns();
    let s_unchanged = interns.intern_str("Unchanged");
    let s_removed = interns.intern_str("Removed");
    let s_replaced = interns.intern_str("Replaced");
    let s_payload = interns.intern_str("_0");
    let s_rc = interns.intern_str("Rc");

    // Non-Copy, `needs_drop == true` Rc-like handle type (opaque JS value lane at depth >= 1).
    let rc_ty = TypeId(340);
    let mut rc_desc = descriptor(
        rc_ty,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 340,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_payload),
                    ty: U32,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta {
                    candidate: mires_object::jir::types::StructCandidate::Rc(
                        mires_object::jir::types::HeapAllocator::Global,
                    ),
                    ..mires_object::jir::types::StructMeta::default()
                },
            },
        },
    );
    rc_desc.layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap())
        .with_drop(DropKind::Structural);
    rc_desc.js.is_indirect = false;
    rc_desc.js.needs_clone = false;
    interns.types.insert(rc_desc);

    // 3-variant enum `UpdateResult { Unchanged, Removed, Replaced(Rc) }` (`needs_drop == true`).
    let upd_ty = TypeId(341);
    let mut upd_desc = descriptor(
        upd_ty,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 341,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_unchanged,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_removed,
                        fields: IndexVec::new(),
                        logical_discr: 1,
                    },
                    VariantDescriptor {
                        name: s_replaced,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_payload),
                            ty: rc_ty,
                            offset: 4,
                        }]),
                        logical_discr: 2,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
    );
    upd_desc.layout = LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap())
        .with_drop(DropKind::Structural);
    upd_desc.js.is_indirect = true;
    upd_desc.js.needs_clone = true;
    upd_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(upd_desc);
    interns
        .types
        .set_specialized_enum_repr(upd_ty, SpecializedEnumRepr::IntTag { fieldless: false });

    let opaque_rc = BTreeSet::from([rc_ty]);
    let shape = tagged_result_shape_with_opaque(&interns.types, upd_ty, Some(&opaque_rc))
        .expect("3-variant UpdateResult with needs_drop Rc payload must form TaggedShape");
    assert_eq!(shape.fields(), 2);
    assert_eq!(shape.payload_lanes, 1);
    assert!(shape.is_small_virtual_enum(&interns.types));
    assert!(!shape.payload_needs_clone(&interns.types));
    assert_eq!(shape.active_variants_for_slot(0), vec![2]);
    assert!(shape.slot_may_hold_object(0));
    assert!(shape.lane_for_field(&interns.types, 2, 0).is_some());

    // Positive 1: caller switches on `Discriminant(res)`, reads `Field(res, 2, 0)`, or returns
    // `res` directly through a `Phi` merge when returning `UpdateResult`.
    let callee_id = item(900);
    let callee_sym = interns.intern_str("update_node");
    let mut b = FuncBuilder::new(
        item(901),
        Signature {
            arguments: vec![U32],
            result: upd_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let cond = b.param(U32, NO_ORIGIN);
    let bb_a = b.block();
    let bb_b = b.block();
    let bb_merge = b.block();
    let bb_ret = b.block();
    let bb_replaced = b.block();
    b.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, bb_a)],
            default: BlockTarget::bare(bb_b),
        },
    );
    let call_a = b.op(
        bb_a,
        OpKind::Call {
            callee: RCallee::Direct {
                item: callee_id,
                link_name: callee_sym,
            },
            args: Vec::new(),
            semantic: crate::jir::semantic::CallSemantic::Ordinary,
            track_caller: CallerLocation::None,
        },
        upd_ty,
        NO_ORIGIN,
    );
    b.terminate(bb_a, RTerm::Goto(BlockTarget::new(bb_merge, vec![call_a])));
    let agg_u = b.op(
        bb_b,
        OpKind::Aggregate {
            ty: upd_ty,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        upd_ty,
        NO_ORIGIN,
    );
    b.terminate(bb_b, RTerm::Goto(BlockTarget::new(bb_merge, vec![agg_u])));
    let merged = b.block_param(bb_merge, upd_ty, NO_ORIGIN);
    let discr = b.op(bb_merge, OpKind::Discriminant(merged), U32, NO_ORIGIN);
    b.terminate(
        bb_merge,
        RTerm::Switch {
            scrut: discr,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(2, bb_replaced)],
            default: BlockTarget::bare(bb_ret),
        },
    );
    let _rc = b.op(
        bb_replaced,
        OpKind::Field {
            base: merged,
            variant: Some(2),
            field: 0,
        },
        rc_ty,
        NO_ORIGIN,
    );
    b.terminate(bb_replaced, RTerm::Return(Some(merged)));
    b.terminate(bb_ret, RTerm::Return(Some(merged)));
    let f_unboxed = b.finish();
    assert!(
        tagged_result_site_unboxed_for_test(&f_unboxed, &interns.types, call_a, &shape, true),
        "Phi + Switch + Field + same-type Return passthrough must classify as unboxed"
    );
    assert!(
        !tagged_result_site_unboxed_for_test(&f_unboxed, &interns.types, call_a, &shape, false),
        "Return passthrough when caller does NOT return same TaggedShape must fail closed"
    );
}

#[test]
fn small_three_variant_enum_plans_recursive_needs_drop_invoke_phi_and_escaping_callers() {
    use crate::jir::semantic::{BasicBlock, Body, FnBody, Terminator};
    use crate::jir::summary::{ItemSummary, PhysicalSummary};
    use crate::jir::types::VariantDescriptor;

    let mut interns = interns();
    let s_unchanged = interns.intern_str("Unchanged");
    let s_removed = interns.intern_str("Removed");
    let s_replaced = interns.intern_str("Replaced");
    let s_payload = interns.intern_str("_0");
    let s_rc = interns.intern_str("Rc");
    let s_step = interns.intern_str("hamt_step");
    let s_all_esc = interns.intern_str("all_escaping_step");

    let rc_ty = TypeId(920);
    let mut rc_desc = descriptor(
        rc_ty,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 920,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_payload),
                    ty: U32,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta {
                    candidate: mires_object::jir::types::StructCandidate::Rc(
                        mires_object::jir::types::HeapAllocator::Global,
                    ),
                    ..mires_object::jir::types::StructMeta::default()
                },
            },
        },
    );
    rc_desc.layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap())
        .with_drop(DropKind::Structural);
    rc_desc.js.is_indirect = false;
    rc_desc.js.needs_clone = false;
    interns.types.insert(rc_desc);

    let upd_ty = TypeId(921);
    let mut upd_desc = descriptor(
        upd_ty,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 921,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_unchanged,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_removed,
                        fields: IndexVec::new(),
                        logical_discr: 1,
                    },
                    VariantDescriptor {
                        name: s_replaced,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_payload),
                            ty: rc_ty,
                            offset: 4,
                        }]),
                        logical_discr: 2,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
    );
    upd_desc.layout = LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap())
        .with_drop(DropKind::Structural);
    upd_desc.js.is_indirect = true;
    upd_desc.js.needs_clone = true;
    upd_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(upd_desc);
    interns
        .types
        .set_specialized_enum_repr(upd_ty, SpecializedEnumRepr::IntTag { fieldless: false });
    let shared = std::sync::Arc::new(interns);

    // Recursive `hamt_step(depth: u32, node: Rc) -> UpdateResult` with `Invoke` + `Phi` join.
    let step_id = item(910);
    let mut sb = FuncBuilder::new(step_id, signature(vec![U32, rc_ty], upd_ty));
    let depth = sb.param(U32, NO_ORIGIN);
    let node = sb.param(rc_ty, NO_ORIGIN);
    let b_u = sb.block();
    let b_r = sb.block();
    let b_rec = sb.block();
    let b_norm = sb.block();
    let b_unwind = sb.block();
    let b_repl = sb.block();
    let b_ret = sb.block();
    let p_ret = sb.block_param(b_ret, upd_ty, NO_ORIGIN);
    sb.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: depth,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(0, b_u), SwitchCase::bare(1, b_r)],
            default: BlockTarget::bare(b_rec),
        },
    );
    let v_u = sb.op(
        b_u,
        OpKind::Aggregate {
            ty: upd_ty,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        upd_ty,
        NO_ORIGIN,
    );
    sb.terminate(b_u, RTerm::Goto(BlockTarget::new(b_ret, vec![v_u])));
    let v_r = sb.op(
        b_r,
        OpKind::Aggregate {
            ty: upd_ty,
            variant: 2,
            active_field: None,
            fields: vec![node],
        },
        upd_ty,
        NO_ORIGIN,
    );
    sb.terminate(b_r, RTerm::Goto(BlockTarget::new(b_ret, vec![v_r])));
    let sub = sb.invoke_op(
        b_rec,
        CallLikeThrowingOpKind::Call {
            callee: RCallee::Direct {
                item: step_id,
                link_name: s_step,
            },
            args: vec![depth, node],
            track_caller: CallerLocation::None,
            semantic: crate::jir::semantic::CallSemantic::Ordinary,
        },
        upd_ty,
        NO_ORIGIN,
        BlockTarget::bare(b_norm),
        BlockTarget::bare(b_unwind),
    );
    sb.terminate(b_unwind, RTerm::Throw(None));
    let discr = sb.op(b_norm, OpKind::Discriminant(sub), U32, NO_ORIGIN);
    sb.terminate(
        b_norm,
        RTerm::Switch {
            scrut: discr,
            scrut_ty: U32,
            cases: vec![SwitchCase::bare(2, b_repl)],
            default: BlockTarget::new(b_ret, vec![sub]),
        },
    );
    let inner = sb.op(
        b_repl,
        OpKind::Field {
            base: sub,
            variant: Some(2),
            field: 0,
        },
        rc_ty,
        NO_ORIGIN,
    );
    let rewrapped = sb.op(
        b_repl,
        OpKind::Aggregate {
            ty: upd_ty,
            variant: 2,
            active_field: None,
            fields: vec![inner],
        },
        upd_ty,
        NO_ORIGIN,
    );
    sb.terminate(
        b_repl,
        RTerm::Goto(BlockTarget::new(b_ret, vec![rewrapped])),
    );
    sb.terminate(b_ret, RTerm::Return(Some(p_ret)));
    let step_func = sb.finish();

    // Escaping exported caller calling `hamt_step`.
    let entry_id = item(911);
    let mut eb = FuncBuilder::new(entry_id, signature(vec![U32, rc_ty], upd_ty));
    let ed = eb.param(U32, NO_ORIGIN);
    let en = eb.param(rc_ty, NO_ORIGIN);
    let eres = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: step_id,
                link_name: s_step,
            },
            args: vec![ed, en],
            track_caller: CallerLocation::None,
            semantic: crate::jir::semantic::CallSemantic::Ordinary,
        },
        upd_ty,
        NO_ORIGIN,
    );
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(eres)));
    let entry_func = eb.finish();

    // Fail-closed callee whose ONLY caller escapes -> must NOT flatten.
    let all_esc_id = item(912);
    let mut ab = FuncBuilder::new(all_esc_id, signature(vec![rc_ty], upd_ty));
    let an = ab.param(rc_ty, NO_ORIGIN);
    let av = ab.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: upd_ty,
            variant: 2,
            active_field: None,
            fields: vec![an],
        },
        upd_ty,
        NO_ORIGIN,
    );
    ab.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(av)));
    let all_esc_func = ab.finish();

    let esc_only_caller_id = item(913);
    let mut cb = FuncBuilder::new(esc_only_caller_id, signature(vec![rc_ty], upd_ty));
    let cn = cb.param(rc_ty, NO_ORIGIN);
    let cres = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: all_esc_id,
                link_name: s_all_esc,
            },
            args: vec![cn],
            track_caller: CallerLocation::None,
            semantic: crate::jir::semantic::CallSemantic::Ordinary,
        },
        upd_ty,
        NO_ORIGIN,
    );
    cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cres)));
    let esc_only_caller_func = cb.finish();

    let make_link_item = |name: &str, id: ItemId, sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = crate::item::LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            shared.clone(),
        );
        it
    };

    let n_step = JsName::new("hamt_step".to_owned());
    let n_entry = JsName::new("entry".to_owned());
    let n_all_esc = JsName::new("all_escaping_step".to_owned());
    let n_esc_caller = JsName::new("esc_only_caller".to_owned());
    let table = BTreeMap::from([
        (
            n_step.clone(),
            make_link_item(
                "hamt_step",
                step_id,
                step_func.sig.clone(),
                false,
                &["hamt_step"],
            ),
        ),
        (
            n_entry.clone(),
            make_link_item(
                "entry",
                entry_id,
                entry_func.sig.clone(),
                true,
                &["hamt_step"],
            ),
        ),
        (
            n_all_esc.clone(),
            make_link_item(
                "all_escaping_step",
                all_esc_id,
                all_esc_func.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            n_esc_caller.clone(),
            make_link_item(
                "esc_only_caller",
                esc_only_caller_id,
                esc_only_caller_func.sig.clone(),
                true,
                &["all_escaping_step"],
            ),
        ),
    ]);
    let funcs = BTreeMap::from([
        (n_step, Ok(step_func)),
        (n_entry, Ok(entry_func)),
        (n_all_esc, Ok(all_esc_func)),
        (n_esc_caller, Ok(esc_only_caller_func)),
    ]);

    let speed_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let opaque_rc = BTreeSet::from([rc_ty]);
    let excluded = BTreeSet::new();
    let mut input = AbiPlan::input(
        &table,
        &funcs,
        &speed_opts,
        &excluded,
        crate::analysis::reach::InterceptedOpPolicy::baseline(),
    );
    input.opaque_types = Some(&opaque_rc);
    let plan = AbiPlan::plan_with_effects(input);
    let sig = plan
        .call_signature(step_id)
        .expect("recursive needs_drop Invoke 3-variant UpdateResult must get flat Tagged result");
    let tagged = sig
        .result
        .as_ref()
        .and_then(|r| r.tagged())
        .expect("must select FlatResultKind::Tagged");
    assert!(tagged.is_small_virtual_enum(&shared.types));
    assert_eq!(tagged.fields(), 2);
    assert_eq!(sig.spill, 1);
    assert!(
        plan.sentinel_err_name().is_none(),
        "VirtualTagged must NOT require a $se sentinel binding"
    );
    assert!(
        plan.call_signature(all_esc_id).is_none(),
        "callee whose only callers escape must fail closed and stay unflattened"
    );
}

#[test]
fn direct_ref_flattens_readonly_mut_rc_and_rejects_reassigned_slot() {
    use mires_object::jir::semantic::{
        BasicBlock, Body, BodySemantic, CallSemantic, FnBody, StandardOperation, Terminator,
    };
    use mires_object::jir::types::IntFacts;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use crate::jir::summary::{ItemSummary, PhysicalSummary};

    let mut interns = Interns::default();
    let align4 = NonZeroU64::new(4).unwrap();
    let s_node = interns.intern_str("Node");
    let s_val = interns.intern_str("val");
    let s_rc = interns.intern_str("Rc");
    let s_uncommitted_rc = interns.intern_str("Rc");
    let s_recurse = interns.intern_str("hamt_recurse");
    let s_read = interns.intern_str("hamt_read");
    let s_reassign = interns.intern_str("list_reassign");
    let s_fwd_reassign = interns.intern_str("caller_of_reassign");
    let s_make_mut_fn = interns.intern_str("make_mut_callee");
    let s_uncommitted_fn = interns.intern_str("uncommitted_rc_callee");
    let s_rc_deref = interns.intern_str("rc_deref");
    let s_rc_get_mut = interns.intern_str("rc_get_mut");
    let s_rc_make_mut = interns.intern_str("rc_make_mut");

    let t_u32 = U32;
    let t_node = TypeId(400);
    let t_ref_node = TypeId(401);
    let t_mut_node = TypeId(402);
    let t_opt_mut_node = TypeId(403);
    let t_rc = TypeId(404);
    let t_ref_rc = TypeId(405);
    let t_mut_rc = TypeId(406);
    let t_uncommitted_rc = TypeId(407);
    let t_mut_uncommitted_rc = TypeId(408);

    interns.types.insert(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(t_u32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_node,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 400,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_node,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_val),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(t_node)
        },
    });
    let mk_ptr = |id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Reference { pointee, mutable },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Pointer(form),
            ..JsFacts::plain(id)
        },
    };
    interns
        .types
        .insert(mk_ptr(t_ref_node, t_node, false, PointerForm::Thin));
    interns
        .types
        .insert(mk_ptr(t_mut_node, t_node, true, PointerForm::Thin));
    interns.types.insert(TypeDescriptor {
        id: t_opt_mut_node,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 403,
            },
            args: vec![t_mut_node],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Opaque,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts::plain(t_opt_mut_node),
    });

    let mk_rc = |id: TypeId, hash: u64, name: StrId| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: hash,
            },
            args: vec![t_node],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Own),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            ..JsFacts::plain(id)
        },
    };
    interns.types.insert(mk_rc(t_rc, 404, s_rc));
    interns
        .types
        .insert(mk_ptr(t_ref_rc, t_rc, false, PointerForm::Slot));
    interns
        .types
        .insert(mk_ptr(t_mut_rc, t_rc, true, PointerForm::Slot));
    interns
        .types
        .insert(mk_rc(t_uncommitted_rc, 407, s_uncommitted_rc));
    interns.types.insert(mk_ptr(
        t_mut_uncommitted_rc,
        t_uncommitted_rc,
        true,
        PointerForm::Slot,
    ));

    let shared = Arc::new(interns);
    let id_rc_deref = item(940);
    let id_rc_get_mut = item(941);
    let id_rc_make_mut = item(942);
    let id_read = item(943);
    let id_recurse = item(944);
    let id_reassign = item(945);
    let id_fwd_reassign = item(946);
    let id_make_mut_callee = item(947);
    let id_uncommitted = item(948);
    let id_driver = item(949);

    // 1. `hamt_read(a: &Rc<Node>) -> u32`: calls `RcDeref(a)` and reads `node.val`.
    let read_func = {
        let mut b = FuncBuilder::new(id_read, signature(vec![t_ref_rc], t_u32));
        let a = b.param(t_ref_rc, NO_ORIGIN);
        let node_ref = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_rc_deref,
                    link_name: s_rc_deref,
                },
                args: vec![a],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            },
            t_ref_node,
            NO_ORIGIN,
        );
        let node = b.op(
            FuncBuilder::ENTRY,
            OpKind::Deref(node_ref),
            t_node,
            NO_ORIGIN,
        );
        let val = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: node,
                variant: None,
                field: 0,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(val)));
        b.finish()
    };

    // 2. `hamt_recurse(a: &mut Rc<Node>, depth: u32) -> u32`:
    //    calls `RcGetMut(a)`, reborrows `a` to call `hamt_read(&*a)`, and recurses via `hamt_recurse(a, 0)`.
    let recurse_func = {
        let mut b = FuncBuilder::new(id_recurse, signature(vec![t_mut_rc, t_u32], t_u32));
        let a = b.param(t_mut_rc, NO_ORIGIN);
        let depth = b.param(t_u32, NO_ORIGIN);
        let bb_base = b.block();
        let bb_rec = b.block();
        let _gm = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_rc_get_mut,
                    link_name: s_rc_get_mut,
                },
                args: vec![a],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcGetMut),
            },
            t_opt_mut_node,
            NO_ORIGIN,
        );
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: depth,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(0, bb_base)],
                default: BlockTarget::bare(bb_rec),
            },
        );
        let a_shared = b.op(
            bb_base,
            OpKind::BorrowView {
                root: Root::Value(a),
                path: vec![Proj::Deref],
                mutable: false,
            },
            t_ref_rc,
            NO_ORIGIN,
        );
        let rv = b.op(
            bb_base,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_read,
                    link_name: s_read,
                },
                args: vec![a_shared],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(bb_base, RTerm::Return(Some(rv)));
        let zero = b.op(
            bb_rec,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_u32,
            NO_ORIGIN,
        );
        let rec = b.op(
            bb_rec,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_recurse,
                    link_name: s_recurse,
                },
                args: vec![a, zero],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(bb_rec, RTerm::Return(Some(rec)));
        b.finish()
    };

    // 3. Negative: `list_reassign(a: &mut Rc<Node>, next: Rc<Node>) -> u32` writes `*a = next`.
    let reassign_func = {
        let mut b = FuncBuilder::new(id_reassign, signature(vec![t_mut_rc, t_rc], t_u32));
        let a = b.param(t_mut_rc, NO_ORIGIN);
        let next = b.param(t_rc, NO_ORIGIN);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: a, v: next },
            NO_ORIGIN,
        );
        let c = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
        b.finish()
    };

    // 4. Negative (fixpoint): `caller_of_reassign(a: &mut Rc<Node>, next: Rc<Node>) -> u32`
    //    forwards `a` to `list_reassign` -> must ALSO lose `DirectRef`!
    let fwd_reassign_func = {
        let mut b = FuncBuilder::new(id_fwd_reassign, signature(vec![t_mut_rc, t_rc], t_u32));
        let a = b.param(t_mut_rc, NO_ORIGIN);
        let next = b.param(t_rc, NO_ORIGIN);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_reassign,
                    link_name: s_reassign,
                },
                args: vec![a, next],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        b.finish()
    };

    // 5. Negative: `make_mut_callee(a: &mut Rc<Node>) -> u32` calls `RcMakeMut(a)`.
    let make_mut_callee_func = {
        let mut b = FuncBuilder::new(id_make_mut_callee, signature(vec![t_mut_rc], t_u32));
        let a = b.param(t_mut_rc, NO_ORIGIN);
        let node_mut = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_rc_make_mut,
                    link_name: s_rc_make_mut,
                },
                args: vec![a],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcMakeMut),
            },
            t_mut_node,
            NO_ORIGIN,
        );
        let node = b.op(
            FuncBuilder::ENTRY,
            OpKind::Deref(node_mut),
            t_node,
            NO_ORIGIN,
        );
        let val = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: node,
                variant: None,
                field: 0,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(val)));
        b.finish()
    };

    // 6. Negative: `uncommitted_rc_callee(a: &mut UncommittedRc) -> u32` (`t_uncommitted_rc` NOT in `opaque_types`).
    let uncommitted_func = {
        let mut b = FuncBuilder::new(id_uncommitted, signature(vec![t_mut_uncommitted_rc], t_u32));
        let a = b.param(t_mut_uncommitted_rc, NO_ORIGIN);
        let _v = b.op(
            FuncBuilder::ENTRY,
            OpKind::Deref(a),
            t_uncommitted_rc,
            NO_ORIGIN,
        );
        let c = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
        b.finish()
    };

    // Exported driver calling all callees.
    let mut driver_func = {
        let mut b = FuncBuilder::new(
            id_driver,
            signature(vec![t_mut_rc, t_rc, t_mut_uncommitted_rc], t_u32),
        );
        let a = b.param(t_mut_rc, NO_ORIGIN);
        let next = b.param(t_rc, NO_ORIGIN);
        let u = b.param(t_mut_uncommitted_rc, NO_ORIGIN);
        let one = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            t_u32,
            NO_ORIGIN,
        );
        let r0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_recurse,
                    link_name: s_recurse,
                },
                args: vec![a, one],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        let _r1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_fwd_reassign,
                    link_name: s_fwd_reassign,
                },
                args: vec![a, next],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        let _r2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_make_mut_callee,
                    link_name: s_make_mut_fn,
                },
                args: vec![a],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        let _r3 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_uncommitted,
                    link_name: s_uncommitted_fn,
                },
                args: vec![u],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r0)));
        b.finish()
    };

    let make_link = |name: &str, id: ItemId, sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = crate::item::LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            shared.clone(),
        );
        it
    };

    let table = BTreeMap::from([
        (
            JsName::new("hamt_read".to_owned()),
            make_link("hamt_read", id_read, read_func.sig.clone(), false, &[]),
        ),
        (
            JsName::new("hamt_recurse".to_owned()),
            make_link(
                "hamt_recurse",
                id_recurse,
                recurse_func.sig.clone(),
                false,
                &["hamt_read", "hamt_recurse"],
            ),
        ),
        (
            JsName::new("list_reassign".to_owned()),
            make_link(
                "list_reassign",
                id_reassign,
                reassign_func.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::new("caller_of_reassign".to_owned()),
            make_link(
                "caller_of_reassign",
                id_fwd_reassign,
                fwd_reassign_func.sig.clone(),
                false,
                &["list_reassign"],
            ),
        ),
        (
            JsName::new("make_mut_callee".to_owned()),
            make_link(
                "make_mut_callee",
                id_make_mut_callee,
                make_mut_callee_func.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::new("uncommitted_rc_callee".to_owned()),
            make_link(
                "uncommitted_rc_callee",
                id_uncommitted,
                uncommitted_func.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::new("driver".to_owned()),
            make_link(
                "driver",
                id_driver,
                driver_func.sig.clone(),
                true,
                &[
                    "hamt_recurse",
                    "caller_of_reassign",
                    "make_mut_callee",
                    "uncommitted_rc_callee",
                ],
            ),
        ),
    ]);

    let mut recurse_rewritten = recurse_func.clone();
    let mut read_rewritten = read_func.clone();
    let funcs = BTreeMap::from([
        (JsName::new("hamt_read".to_owned()), Ok(read_func)),
        (JsName::new("hamt_recurse".to_owned()), Ok(recurse_func)),
        (JsName::new("list_reassign".to_owned()), Ok(reassign_func)),
        (
            JsName::new("caller_of_reassign".to_owned()),
            Ok(fwd_reassign_func),
        ),
        (
            JsName::new("make_mut_callee".to_owned()),
            Ok(make_mut_callee_func),
        ),
        (
            JsName::new("uncommitted_rc_callee".to_owned()),
            Ok(uncommitted_func),
        ),
        (JsName::new("driver".to_owned()), Ok(driver_func.clone())),
    ]);

    let speed_opts = Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let opaque_rc = BTreeSet::from([t_rc]);
    let excluded = BTreeSet::new();
    let mut input = AbiPlan::input(
        &table,
        &funcs,
        &speed_opts,
        &excluded,
        crate::analysis::reach::InterceptedOpPolicy::baseline(),
    );
    input.opaque_types = Some(&opaque_rc);
    let plan = AbiPlan::plan_with_effects(input);

    let rec_sig = plan
        .call_signature(id_recurse)
        .expect("read-only &mut Rc<Node> recursive callee must get DirectRef");
    assert!(
        rec_sig.params[0]
            .as_ref()
            .is_some_and(|p| matches!(p.kind, FlatParamKind::DirectRef { mutable: true })),
        "hamt_recurse param 0 must be FlatParamKind::DirectRef {{ mutable: true }}, got {:?}",
        rec_sig.params[0]
    );
    let read_sig = plan
        .call_signature(id_read)
        .expect("read-only &Rc<Node> callee must get DirectRef");
    assert!(
        read_sig.params[0]
            .as_ref()
            .is_some_and(|p| matches!(p.kind, FlatParamKind::DirectRef { mutable: false })),
        "hamt_read param 0 must be FlatParamKind::DirectRef {{ mutable: false }}, got {:?}",
        read_sig.params[0]
    );

    assert!(
        plan.call_signature(id_reassign).is_none(),
        "callee executing StoreThrough(*a = next) MUST NOT get DirectRef"
    );
    assert!(
        plan.call_signature(id_fwd_reassign).is_none(),
        "caller forwarding &mut Rc<Node> to a reassigning callee MUST drop DirectRef in fixpoint"
    );
    assert!(
        plan.call_signature(id_make_mut_callee).is_none(),
        "callee calling Rc::make_mut MUST NOT get DirectRef"
    );
    assert!(
        plan.call_signature(id_uncommitted).is_none(),
        "uncommitted Rc<T> (absent from opaque_types) MUST NOT get DirectRef"
    );

    // Rewrite callees and callers and verify all resulting SSA passes `Func::verify`.
    rewrite_callee_with(&mut read_rewritten, read_sig, Some(&shared.types));
    rewrite_callee_with(&mut recurse_rewritten, rec_sig, Some(&shared.types));
    rewrite_calls(&mut recurse_rewritten, &plan, Some(&shared.types));
    rewrite_calls(&mut driver_func, &plan, Some(&shared.types));
    assert_eq!(recurse_rewritten.sig.arguments[0], t_rc);
    assert_eq!(read_rewritten.sig.arguments[0], t_rc);
    read_rewritten
        .verify(&shared.types)
        .expect("rewritten DirectRef leaf callee must pass SSA verification");
    recurse_rewritten
        .verify(&shared.types)
        .expect("rewritten DirectRef recursive callee must pass SSA verification");
    driver_func
        .verify(&shared.types)
        .expect("rewritten DirectRef caller must pass SSA verification");
    assert!(
        driver_func.blocks[RBlockId(0)]
            .plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::Deref(_))),
        "caller must deref &mut Rc<Node> slot before calling DirectRef callee"
    );
}

#[test]
fn owning_rc_arg_peeling_to_raw_ptr_does_not_block_shared_direct_ref_while_raw_ptr_does() {
    use crate::jir::semantic::{
        BasicBlock, Body, CallSemantic, DefinitionId, FnBody, StandardOperation, Terminator,
    };
    use crate::jir::types::{
        AdtKind, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntFacts, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta,
        TransparentField,
    };
    use crate::jir::{ItemSummary, PhysicalSummary};
    use std::sync::Arc;

    let mut interns = Interns::new();
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    let s_inner = interns.intern_str("Inner");
    let s_nonnull = interns.intern_str("NonNull");
    let s_rc = interns.intern_str("Rc");
    let s_ptr = interns.intern_str("ptr");
    let s_val = interns.intern_str("val");

    let t_u32 = U32;
    let t_inner = TypeId(500);
    let t_raw_inner = TypeId(501);
    let t_nonnull_inner = TypeId(502);
    let t_rc_peeling_raw = TypeId(503);
    let t_ref_rc = TypeId(504);

    interns.types.insert(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(t_u32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_inner,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 500,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_inner,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_val),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_inner)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_raw_inner,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_inner,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(t_raw_inner)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_nonnull_inner,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 502,
            },
            args: vec![t_inner],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nonnull,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_ptr),
                    ty: t_raw_inner,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            peeled: t_raw_inner,
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: t_raw_inner,
            }),
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(t_nonnull_inner)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_rc_peeling_raw,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 503,
            },
            args: vec![t_inner],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_ptr),
                    ty: t_nonnull_inner,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            is_indirect: false,
            peeled: t_raw_inner,
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: t_nonnull_inner,
            }),
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(t_rc_peeling_raw)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_rc,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_rc_peeling_raw,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(t_ref_rc)
        },
    });

    // Direct helper check: owning `Rc<T>` stops peel before internal `NonNull`/`*const`, whereas
    // genuine `*const T` and `NonNull<T>` remain raw pointers.
    assert!(
        !super::plan::arg_may_carry_raw_pointer(&interns.types, t_rc_peeling_raw),
        "owning Rc<T> whose transparent chain peels to NonNull/*const must not count as a raw pointer arg"
    );
    assert!(
        super::plan::arg_may_carry_raw_pointer(&interns.types, t_raw_inner),
        "raw *const T must count as a raw pointer arg"
    );
    assert!(
        super::plan::arg_may_carry_raw_pointer(&interns.types, t_nonnull_inner),
        "NonNull<T> peeling to *const T must count as a raw pointer arg"
    );

    // End-to-end plan check:
    // - `with_owned_rc(&Rc<Inner>, Rc<Inner>)` MUST get `DirectRef { mutable: false }` on param 0.
    // - `with_raw_ptr(&Rc<Inner>, *const Inner)` and `with_nonnull(&Rc<Inner>, NonNull<Inner>)`
    //   MUST fail closed and NOT get `DirectRef` on param 0.
    let s_with_rc = interns.intern_str("with_owned_rc");
    let s_with_raw = interns.intern_str("with_raw_ptr");
    let s_with_nn = interns.intern_str("with_nonnull");
    let s_rc_deref = interns.intern_str("rc_deref_inner");
    let t_ref_inner = TypeId(505);
    interns.types.insert(TypeDescriptor {
        id: t_ref_inner,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_inner,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(t_ref_inner)
        },
    });

    let id_rc_deref = item(510);
    let id_with_rc = item(511);
    let id_with_raw = item(512);
    let id_with_nn = item(513);
    let id_driver = item(514);

    let mk_callee = |id: ItemId, extra_ty: TypeId| {
        let mut b = FuncBuilder::new(id, signature(vec![t_ref_rc, extra_ty], t_u32));
        let a = b.param(t_ref_rc, NO_ORIGIN);
        let _extra = b.param(extra_ty, NO_ORIGIN);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_rc_deref,
                    link_name: s_rc_deref,
                },
                args: vec![a],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            },
            t_ref_inner,
            NO_ORIGIN,
        );
        let inner = b.op(FuncBuilder::ENTRY, OpKind::Deref(r), t_inner, NO_ORIGIN);
        let val = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: inner,
                variant: None,
                field: 0,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(val)));
        b.finish()
    };

    let f_with_rc = mk_callee(id_with_rc, t_rc_peeling_raw);
    let f_with_raw = mk_callee(id_with_raw, t_raw_inner);
    let f_with_nn = mk_callee(id_with_nn, t_nonnull_inner);
    let f_driver = {
        let mut b = FuncBuilder::new(
            id_driver,
            signature(
                vec![t_ref_rc, t_rc_peeling_raw, t_raw_inner, t_nonnull_inner],
                t_u32,
            ),
        );
        let a = b.param(t_ref_rc, NO_ORIGIN);
        let owned = b.param(t_rc_peeling_raw, NO_ORIGIN);
        let raw = b.param(t_raw_inner, NO_ORIGIN);
        let nn = b.param(t_nonnull_inner, NO_ORIGIN);
        let r0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_with_rc,
                    link_name: s_with_rc,
                },
                args: vec![a, owned],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        let _r1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_with_raw,
                    link_name: s_with_raw,
                },
                args: vec![a, raw],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        let _r2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_with_nn,
                    link_name: s_with_nn,
                },
                args: vec![a, nn],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r0)));
        b.finish()
    };

    let shared = Arc::new(interns);
    let make_link = |name: &str, id: ItemId, sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = crate::item::LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            Arc::clone(&shared),
        );
        it
    };
    let mut table = BTreeMap::new();
    table.insert(
        JsName::new("with_owned_rc".to_owned()),
        make_link(
            "with_owned_rc",
            id_with_rc,
            f_with_rc.sig.clone(),
            false,
            &[],
        ),
    );
    table.insert(
        JsName::new("with_raw_ptr".to_owned()),
        make_link(
            "with_raw_ptr",
            id_with_raw,
            f_with_raw.sig.clone(),
            false,
            &[],
        ),
    );
    table.insert(
        JsName::new("with_nonnull".to_owned()),
        make_link(
            "with_nonnull",
            id_with_nn,
            f_with_nn.sig.clone(),
            false,
            &[],
        ),
    );
    table.insert(
        JsName::new("driver".to_owned()),
        make_link(
            "driver",
            id_driver,
            f_driver.sig.clone(),
            true,
            &["with_owned_rc", "with_raw_ptr", "with_nonnull"],
        ),
    );
    let funcs = BTreeMap::from([
        (JsName::new("with_owned_rc".to_owned()), Ok(f_with_rc)),
        (JsName::new("with_raw_ptr".to_owned()), Ok(f_with_raw)),
        (JsName::new("with_nonnull".to_owned()), Ok(f_with_nn)),
        (JsName::new("driver".to_owned()), Ok(f_driver)),
    ]);

    let speed_opts = Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let opaque_rc = BTreeSet::from([t_rc_peeling_raw]);
    let excluded = BTreeSet::new();
    let mut input = AbiPlan::input(
        &table,
        &funcs,
        &speed_opts,
        &excluded,
        crate::analysis::reach::InterceptedOpPolicy::baseline(),
    );
    input.opaque_types = Some(&opaque_rc);
    let plan = AbiPlan::plan_with_effects(input);

    let sig_rc = plan
        .call_signature(id_with_rc)
        .expect("callee with &Rc<Inner> and owned Rc<Inner> arg must keep DirectRef");
    assert!(
        sig_rc.params[0]
            .as_ref()
            .is_some_and(|p| matches!(p.kind, FlatParamKind::DirectRef { mutable: false })),
        "param 0 must be DirectRef {{ mutable: false }}, got {:?}",
        sig_rc.params[0]
    );
    assert!(
        plan.call_signature(id_with_raw).is_none(),
        "SOUNDNESS: callee with raw *const arg MUST NOT get shared DirectRef"
    );
    assert!(
        plan.call_signature(id_with_nn).is_none(),
        "SOUNDNESS: callee with NonNull arg MUST NOT get shared DirectRef"
    );
}

#[test]
fn unbox_scalar_ref_cells_folds_dead_reborrow_derefs_and_keeps_live_reborrows() {
    use crate::jir::types::{IntFacts, JsFacts, JsShape, LayoutFacts, PointerForm};

    let mut interns = Interns::new();
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    let t_u32 = U32;
    let t_raw = TypeId(550);
    let t_ref = TypeId(551);
    interns.types.insert(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(t_u32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_raw,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_u32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(t_raw)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_u32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(t_ref)
        },
    });

    // 1. Positive: single-use `v = BorrowView(p, [Deref])` fed only to `Deref(v)` folds to
    //    `Deref(p)` and eliminates the dead `BorrowView`.
    let mut f_dead = {
        let mut b = FuncBuilder::new(item(560), signature(vec![t_raw], t_u32));
        let p = b.param(t_raw, NO_ORIGIN);
        let v = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(p),
                path: vec![Proj::Deref],
                mutable: false,
            },
            t_ref,
            NO_ORIGIN,
        );
        let d = b.op(FuncBuilder::ENTRY, OpKind::Deref(v), t_u32, NO_ORIGIN);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(d)));
        b.finish()
    };
    super::rewrite::unbox_scalar_ref_cells(&mut f_dead, &interns.types);
    f_dead
        .verify(&interns.types)
        .expect("folded reborrow deref must pass SSA verification");
    assert!(
        !f_dead.blocks[RBlockId(0)]
            .plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::BorrowView { .. })),
        "dead single-use reborrow BorrowView must be removed"
    );

    // 2. Negative: when `v = BorrowView(p, [Deref])` is also returned, `Deref(v)` folds to
    //    `Deref(p)` while `v` remains live (never deleted!).
    let mut f_live = {
        let mut b = FuncBuilder::new(item(561), signature(vec![t_raw], t_ref));
        let p = b.param(t_raw, NO_ORIGIN);
        let v = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(p),
                path: vec![Proj::Deref],
                mutable: false,
            },
            t_ref,
            NO_ORIGIN,
        );
        let _d = b.op(FuncBuilder::ENTRY, OpKind::Deref(v), t_u32, NO_ORIGIN);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
        b.finish()
    };
    super::rewrite::unbox_scalar_ref_cells(&mut f_live, &interns.types);
    f_live
        .verify(&interns.types)
        .expect("live reborrow must remain valid after deref folding");
    assert!(
        f_live.blocks[RBlockId(0)]
            .plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::BorrowView { .. })),
        "SOUNDNESS: reborrow BorrowView with remaining uses must NOT be removed"
    );
}

#[test]
fn wave5_opt_direct_ref_and_enhanced_direct_ref_plan_rewrite_and_fail_closed() {
    use std::sync::Arc;

    use crate::item::LinkJir;
    use crate::jir::semantic::{
        BasicBlock, Body, CallSemantic, FnBody, StandardOperation, Terminator,
    };
    use crate::jir::summary::{ItemSummary, PhysicalSummary};
    use mires_object::jir::types::{IntFacts, VariantDescriptor};

    let mut interns = Interns::new();
    let s_node = interns.intern_str("Node");
    let s_val = interns.intern_str("val");
    let s_rc = interns.intern_str("Rc");
    let s_f0 = interns.intern_str("0");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_rc_deref = interns.intern_str("rc_deref");
    let s_leaf_opt = interns.intern_str("leaf_opt");
    let s_fwd_opt = interns.intern_str("fwd_opt");
    let s_wrap_some = interns.intern_str("wrap_some");
    let s_phi_ref = interns.intern_str("phi_ref");
    let s_bad_store = interns.intern_str("bad_opt_store");
    let s_bad_phi = interns.intern_str("bad_opt_phi");
    let s_bad_raw = interns.intern_str("bad_opt_raw");
    let s_bad_wrap = interns.intern_str("bad_wrap_some");

    let align4 = std::num::NonZeroU64::new(4).unwrap();
    let t_u32 = TypeId(700);
    let t_i32 = TypeId(701);
    let t_node = TypeId(702);
    let t_ref_node = TypeId(703);
    let t_rc = TypeId(704);
    let t_ref_rc = TypeId(705);
    let t_ref_rc_b = TypeId(706);
    let t_opt_ref_rc = TypeId(707);
    let t_opt_rc = TypeId(708);
    let t_raw_u32 = TypeId(709);

    let mk_int = |id: TypeId, signed: bool| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Integer {
            signed,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(id)
        },
    };
    interns.types.insert(mk_int(t_u32, false));
    interns.types.insert(mk_int(t_i32, true));
    interns.types.insert(TypeDescriptor {
        id: t_node,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 702,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_node,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_val),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(t_node)
        },
    });
    let mk_ref = |id: TypeId, pointee: TypeId, form: PointerForm| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Reference {
            pointee,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Pointer(form),
            ..JsFacts::plain(id)
        },
    };
    interns
        .types
        .insert(mk_ref(t_ref_node, t_node, PointerForm::Thin));
    interns.types.insert(TypeDescriptor {
        id: t_rc,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 704,
            },
            args: vec![t_node],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, align4).with_drop(DropKind::Own),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            ..JsFacts::plain(t_rc)
        },
    });
    interns
        .types
        .insert(mk_ref(t_ref_rc, t_rc, PointerForm::Slot));
    interns
        .types
        .insert(mk_ref(t_ref_rc_b, t_rc, PointerForm::Slot));
    interns.types.insert(TypeDescriptor {
        id: t_raw_u32,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_u32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(t_raw_u32)
        },
    });
    let mut insert_opt = |id: TypeId, hash: u64, payload_ty: TypeId, drop: DropKind| {
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: hash,
                },
                args: vec![payload_ty],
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
                                key: FieldKey::Name(s_f0),
                                ty: payload_ty,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, align4).with_drop(drop),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
                ..JsFacts::plain(id)
            },
        });
        interns.types.set_specialized_enum_repr(
            id,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
    };
    insert_opt(t_opt_ref_rc, 707, t_ref_rc, DropKind::None);
    insert_opt(t_opt_rc, 708, t_rc, DropKind::Structural);

    let shared = Arc::new(interns);
    let id_rc_deref = item(960);
    let id_leaf_opt = item(961);
    let id_fwd_opt = item(962);
    let id_wrap_some = item(963);
    let id_phi_ref = item(964);
    let id_bad_store = item(965);
    let id_bad_phi = item(966);
    let id_bad_raw = item(967);
    let id_bad_wrap = item(968);
    let id_driver = item(969);

    // 1. Positive: `leaf_opt(opt: Option<&Rc<Node>>) -> u32` switches on discriminant and reads
    //    `RcDeref` in the `Some` arm.
    let leaf_opt_fn = {
        let mut b = FuncBuilder::new(id_leaf_opt, signature(vec![t_opt_ref_rc], t_u32));
        let opt = b.param(t_opt_ref_rc, NO_ORIGIN);
        let bb_none = b.block();
        let bb_some = b.block();
        let discr = b.op(
            FuncBuilder::ENTRY,
            OpKind::Discriminant(opt),
            t_i32,
            NO_ORIGIN,
        );
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: t_i32,
                cases: vec![SwitchCase::bare(0, bb_none)],
                default: BlockTarget::bare(bb_some),
            },
        );
        let z = b.op(
            bb_none,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(bb_none, RTerm::Return(Some(z)));
        let r = b.op(
            bb_some,
            OpKind::Field {
                base: opt,
                variant: Some(1),
                field: 0,
            },
            t_ref_rc,
            NO_ORIGIN,
        );
        let node_ref = b.op(
            bb_some,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_rc_deref,
                    link_name: s_rc_deref,
                },
                args: vec![r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            },
            t_ref_node,
            NO_ORIGIN,
        );
        let node = b.op(bb_some, OpKind::Deref(node_ref), t_node, NO_ORIGIN);
        let val = b.op(
            bb_some,
            OpKind::Field {
                base: node,
                variant: None,
                field: 0,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(bb_some, RTerm::Return(Some(val)));
        b.finish()
    };

    // 2. Positive: `fwd_opt(opt: Option<&Rc<Node>>) -> u32` forwards `opt` straight to `leaf_opt`.
    let fwd_opt_fn = {
        let mut b = FuncBuilder::new(id_fwd_opt, signature(vec![t_opt_ref_rc], t_u32));
        let opt = b.param(t_opt_ref_rc, NO_ORIGIN);
        let res = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_leaf_opt,
                    link_name: s_leaf_opt,
                },
                args: vec![opt],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
        b.finish()
    };

    // 3. Positive: `wrap_some(r: &Rc<Node>) -> u32` wraps `Some(r)` and calls `fwd_opt(Some(r))`.
    let wrap_some_fn = {
        let mut b = FuncBuilder::new(id_wrap_some, signature(vec![t_ref_rc], t_u32));
        let r = b.param(t_ref_rc, NO_ORIGIN);
        let some = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t_opt_ref_rc,
                variant: 1,
                active_field: None,
                fields: vec![r],
            },
            t_opt_ref_rc,
            NO_ORIGIN,
        );
        let res = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_fwd_opt,
                    link_name: s_fwd_opt,
                },
                args: vec![some],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
        b.finish()
    };

    // 4. Positive: `phi_ref(a: &Rc<Node>, b: &Rc<Node>, flag: u32) -> u32` casts via `Subtype` and
    //    joins `a`/`b` across a `Switch` block parameter before reading `RcDeref`.
    let phi_ref_fn = {
        let mut b = FuncBuilder::new(
            id_phi_ref,
            signature(vec![t_ref_rc, t_ref_rc, t_u32], t_u32),
        );
        let pa = b.param(t_ref_rc, NO_ORIGIN);
        let pb = b.param(t_ref_rc, NO_ORIGIN);
        let flag = b.param(t_u32, NO_ORIGIN);
        let bb_join = b.block();
        let chosen = b.block_param(bb_join, t_ref_rc_b, NO_ORIGIN);
        let pa_sub = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: pa,
                from: t_ref_rc,
                to: t_ref_rc_b,
            },
            t_ref_rc_b,
            NO_ORIGIN,
        );
        let pb_sub = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: pb,
                from: t_ref_rc,
                to: t_ref_rc_b,
            },
            t_ref_rc_b,
            NO_ORIGIN,
        );
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::new(0, BlockTarget::new(bb_join, vec![pa_sub]))],
                default: BlockTarget::new(bb_join, vec![pb_sub]),
            },
        );
        let node_ref = b.op(
            bb_join,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_rc_deref,
                    link_name: s_rc_deref,
                },
                args: vec![chosen],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            },
            t_ref_node,
            NO_ORIGIN,
        );
        let node = b.op(bb_join, OpKind::Deref(node_ref), t_node, NO_ORIGIN);
        let val = b.op(
            bb_join,
            OpKind::Field {
                base: node,
                variant: None,
                field: 0,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(bb_join, RTerm::Return(Some(val)));
        b.finish()
    };

    // 5. Negative: `bad_opt_store(opt, next)` executes `StoreThrough` on unwrapped `&Rc`.
    let bad_store_fn = {
        let mut b = FuncBuilder::new(id_bad_store, signature(vec![t_opt_ref_rc, t_rc], t_u32));
        let opt = b.param(t_opt_ref_rc, NO_ORIGIN);
        let next = b.param(t_rc, NO_ORIGIN);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: opt,
                variant: Some(1),
                field: 0,
            },
            t_ref_rc,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: r, v: next },
            NO_ORIGIN,
        );
        let z = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(z)));
        b.finish()
    };

    // 6. Negative: `bad_opt_phi(opt)` passes unwrapped `&Rc` into a block parameter.
    let bad_phi_fn = {
        let mut b = FuncBuilder::new(id_bad_phi, signature(vec![t_opt_ref_rc], t_u32));
        let opt = b.param(t_opt_ref_rc, NO_ORIGIN);
        let bb1 = b.block();
        let p_ref = b.block_param(bb1, t_ref_rc, NO_ORIGIN);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: opt,
                variant: Some(1),
                field: 0,
            },
            t_ref_rc,
            NO_ORIGIN,
        );
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(bb1, vec![r])),
        );
        let _d = b.op(bb1, OpKind::Deref(p_ref), t_rc, NO_ORIGIN);
        let z = b.op(
            bb1,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(bb1, RTerm::Return(Some(z)));
        b.finish()
    };

    // 7. Negative: `bad_opt_raw(opt, raw)` has a raw-pointer sibling parameter.
    let bad_raw_fn = {
        let mut b = FuncBuilder::new(id_bad_raw, signature(vec![t_opt_ref_rc, t_raw_u32], t_u32));
        let opt = b.param(t_opt_ref_rc, NO_ORIGIN);
        let _raw = b.param(t_raw_u32, NO_ORIGIN);
        let _d = b.op(
            FuncBuilder::ENTRY,
            OpKind::Discriminant(opt),
            t_i32,
            NO_ORIGIN,
        );
        let z = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(z)));
        b.finish()
    };

    // 8. Negative: `bad_wrap_some(r: &Rc<Node>, next: Rc<Node>) -> u32` wraps `Some(r)` and calls
    //    `bad_opt_store` (which fails OptDirectRef), so `bad_wrap_some` must fail closed too.
    let bad_wrap_fn = {
        let mut b = FuncBuilder::new(id_bad_wrap, signature(vec![t_ref_rc, t_rc], t_u32));
        let r = b.param(t_ref_rc, NO_ORIGIN);
        let next = b.param(t_rc, NO_ORIGIN);
        let some = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t_opt_ref_rc,
                variant: 1,
                active_field: None,
                fields: vec![r],
            },
            t_opt_ref_rc,
            NO_ORIGIN,
        );
        let res = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_bad_store,
                    link_name: s_bad_store,
                },
                args: vec![some, next],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
        b.finish()
    };

    // Exported driver invoking all callees.
    let mut driver_fn = {
        let mut b = FuncBuilder::new(
            id_driver,
            signature(vec![t_opt_ref_rc, t_ref_rc, t_rc, t_raw_u32, t_u32], t_u32),
        );
        let opt = b.param(t_opt_ref_rc, NO_ORIGIN);
        let r = b.param(t_ref_rc, NO_ORIGIN);
        let next = b.param(t_rc, NO_ORIGIN);
        let raw = b.param(t_raw_u32, NO_ORIGIN);
        let flag = b.param(t_u32, NO_ORIGIN);
        let r0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_fwd_opt,
                    link_name: s_fwd_opt,
                },
                args: vec![opt],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        let _r1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_wrap_some,
                    link_name: s_wrap_some,
                },
                args: vec![r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        let _r2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_phi_ref,
                    link_name: s_phi_ref,
                },
                args: vec![r, r, flag],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        let _r3 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_bad_phi,
                    link_name: s_bad_phi,
                },
                args: vec![opt],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        let _r4 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_bad_raw,
                    link_name: s_bad_raw,
                },
                args: vec![opt, raw],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        let _r5 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_bad_wrap,
                    link_name: s_bad_wrap,
                },
                args: vec![r, next],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r0)));
        b.finish()
    };

    let make_link = |name: &str, id: ItemId, sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            Arc::clone(&shared),
        );
        it
    };

    let mut leaf_rewritten = leaf_opt_fn.clone();
    let mut fwd_rewritten = fwd_opt_fn.clone();
    let mut wrap_rewritten = wrap_some_fn.clone();
    let mut phi_rewritten = phi_ref_fn.clone();

    let table = BTreeMap::from([
        (
            JsName::new("leaf_opt".to_owned()),
            make_link("leaf_opt", id_leaf_opt, leaf_opt_fn.sig.clone(), false, &[]),
        ),
        (
            JsName::new("fwd_opt".to_owned()),
            make_link(
                "fwd_opt",
                id_fwd_opt,
                fwd_opt_fn.sig.clone(),
                false,
                &["leaf_opt"],
            ),
        ),
        (
            JsName::new("wrap_some".to_owned()),
            make_link(
                "wrap_some",
                id_wrap_some,
                wrap_some_fn.sig.clone(),
                false,
                &["fwd_opt"],
            ),
        ),
        (
            JsName::new("phi_ref".to_owned()),
            make_link("phi_ref", id_phi_ref, phi_ref_fn.sig.clone(), false, &[]),
        ),
        (
            JsName::new("bad_opt_store".to_owned()),
            make_link(
                "bad_opt_store",
                id_bad_store,
                bad_store_fn.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::new("bad_opt_phi".to_owned()),
            make_link(
                "bad_opt_phi",
                id_bad_phi,
                bad_phi_fn.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::new("bad_opt_raw".to_owned()),
            make_link(
                "bad_opt_raw",
                id_bad_raw,
                bad_raw_fn.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::new("bad_wrap_some".to_owned()),
            make_link(
                "bad_wrap_some",
                id_bad_wrap,
                bad_wrap_fn.sig.clone(),
                false,
                &["bad_opt_store"],
            ),
        ),
        (
            JsName::new("driver".to_owned()),
            make_link(
                "driver",
                id_driver,
                driver_fn.sig.clone(),
                true,
                &[
                    "fwd_opt",
                    "wrap_some",
                    "phi_ref",
                    "bad_opt_phi",
                    "bad_opt_raw",
                    "bad_wrap_some",
                ],
            ),
        ),
    ]);
    let funcs = BTreeMap::from([
        (JsName::new("leaf_opt".to_owned()), Ok(leaf_opt_fn)),
        (JsName::new("fwd_opt".to_owned()), Ok(fwd_opt_fn)),
        (JsName::new("wrap_some".to_owned()), Ok(wrap_some_fn)),
        (JsName::new("phi_ref".to_owned()), Ok(phi_ref_fn)),
        (JsName::new("bad_opt_store".to_owned()), Ok(bad_store_fn)),
        (JsName::new("bad_opt_phi".to_owned()), Ok(bad_phi_fn)),
        (JsName::new("bad_opt_raw".to_owned()), Ok(bad_raw_fn)),
        (JsName::new("bad_wrap_some".to_owned()), Ok(bad_wrap_fn)),
        (JsName::new("driver".to_owned()), Ok(driver_fn.clone())),
    ]);

    let speed_opts = Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let opaque_rc = BTreeSet::from([t_rc]);
    let excluded = BTreeSet::new();
    let mut input = AbiPlan::input(
        &table,
        &funcs,
        &speed_opts,
        &excluded,
        crate::analysis::reach::InterceptedOpPolicy::baseline(),
    );
    input.opaque_types = Some(&opaque_rc);
    let plan = AbiPlan::plan_with_effects(input);

    let leaf_sig = plan
        .call_signature(id_leaf_opt)
        .expect("leaf_opt(Option<&Rc<Node>>) must get OptDirectRef");
    assert!(
        leaf_sig.params[0]
            .as_ref()
            .is_some_and(FlatParam::is_opt_direct_ref),
        "expected OptDirectRef on leaf_opt, got {:?}",
        leaf_sig.params[0]
    );
    let fwd_sig = plan
        .call_signature(id_fwd_opt)
        .expect("fwd_opt(Option<&Rc<Node>>) must get OptDirectRef");
    assert!(fwd_sig.params[0]
        .as_ref()
        .is_some_and(FlatParam::is_opt_direct_ref));
    let wrap_sig = plan
        .call_signature(id_wrap_some)
        .expect("wrap_some(&Rc<Node>) forwarding Some(r) to OptDirectRef must get DirectRef");
    assert!(wrap_sig.params[0]
        .as_ref()
        .is_some_and(FlatParam::is_direct_ref));
    let phi_sig = plan
        .call_signature(id_phi_ref)
        .expect("phi_ref(&Rc, &Rc, flag) with Subtype + Switch phi must get DirectRef");
    assert!(phi_sig.params[0]
        .as_ref()
        .is_some_and(FlatParam::is_direct_ref));
    assert!(phi_sig.params[1]
        .as_ref()
        .is_some_and(FlatParam::is_direct_ref));

    assert!(
        plan.call_signature(id_bad_store).is_none(),
        "OptDirectRef must fail closed when unwrapped &Rc is mutated via StoreThrough"
    );
    assert!(
        plan.call_signature(id_bad_phi).is_none(),
        "OptDirectRef must fail closed when unwrapped &Rc crosses a block parameter"
    );
    assert!(
        plan.call_signature(id_bad_raw).is_none(),
        "OptDirectRef must fail closed when callee takes a raw-pointer sibling arg"
    );
    assert!(
        plan.call_signature(id_bad_wrap).is_none(),
        "DirectRef wrapping Some(r) into a non-OptDirectRef callee must fail closed"
    );

    // Rewrite callees and callers and verify all resulting SSA passes `Func::verify`.
    rewrite_callee_with(&mut leaf_rewritten, leaf_sig, Some(&shared.types));
    rewrite_callee_with(&mut fwd_rewritten, fwd_sig, Some(&shared.types));
    rewrite_calls(&mut fwd_rewritten, &plan, Some(&shared.types));
    rewrite_callee_with(&mut wrap_rewritten, wrap_sig, Some(&shared.types));
    rewrite_calls(&mut wrap_rewritten, &plan, Some(&shared.types));
    rewrite_callee_with(&mut phi_rewritten, phi_sig, Some(&shared.types));
    rewrite_calls(&mut driver_fn, &plan, Some(&shared.types));

    assert_eq!(leaf_rewritten.sig.arguments[0], t_opt_rc);
    assert_eq!(fwd_rewritten.sig.arguments[0], t_opt_rc);
    // Forwarded OptDirectRef -> OptDirectRef stays single-block (zero Switch conversion).
    assert_eq!(fwd_rewritten.blocks.len(), 1);
    assert_eq!(wrap_rewritten.sig.arguments[0], t_rc);
    assert_eq!(phi_rewritten.sig.arguments[0], t_rc);
    assert_eq!(phi_rewritten.sig.arguments[1], t_rc);
    leaf_rewritten
        .verify(&shared.types)
        .expect("rewritten OptDirectRef leaf callee must pass SSA verification");
    fwd_rewritten
        .verify(&shared.types)
        .expect("rewritten OptDirectRef forwarding callee must pass SSA verification");
    wrap_rewritten
        .verify(&shared.types)
        .expect("rewritten DirectRef->OptDirectRef wrapper must pass SSA verification");
    phi_rewritten
        .verify(&shared.types)
        .expect("rewritten DirectRef phi callee must pass SSA verification");
    driver_fn
        .verify(&shared.types)
        .expect("rewritten OptDirectRef driver caller must pass SSA verification");
}

#[test]
fn wave5_slice_result_allows_escaping_subslice_and_fails_closed_on_root_escape() {
    use std::sync::Arc;

    use crate::item::LinkJir;
    use crate::jir::semantic::{BasicBlock, Body, CallSemantic, FnBody, Terminator, UnaryOp};
    use crate::jir::summary::{ItemSummary, PhysicalSummary};

    let mut shared = interns();
    let t_slice_u32 = TypeId(720);
    let t_ref_slice = TypeId(721);
    let s_get_ok = shared.intern_str("get_slice_sub");
    let s_get_bad = shared.intern_str("get_slice_root_esc");
    let s_use_slice = shared.intern_str("use_flat_slice");

    shared.types.insert(TypeDescriptor {
        id: t_slice_u32,
        name: None,
        kind: TypeKind::Slice(U32),
        layout: LayoutFacts::unknown(false),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_slice_u32)
        },
    });
    shared.types.insert(TypeDescriptor {
        id: t_ref_slice,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_slice_u32,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::FatSlice),
            ..JsFacts::plain(t_ref_slice)
        },
    });
    let shared = Arc::new(shared);

    let id_get_ok = item(970);
    let id_get_bad = item(971);
    let id_use_slice = item(972);
    let id_caller_ok = item(973);
    let id_caller_bad = item(974);

    let mk_get = |id: ItemId| {
        let mut b = FuncBuilder::new(id, signature(vec![t_ref_slice], t_ref_slice));
        let p = b.param(t_ref_slice, NO_ORIGIN);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p)));
        b.finish()
    };
    let get_ok = mk_get(id_get_ok);
    let get_bad = mk_get(id_get_bad);

    let use_slice_fn = {
        let mut b = FuncBuilder::new(id_use_slice, signature(vec![t_ref_slice], U32));
        let p = b.param(t_ref_slice, NO_ORIGIN);
        let len = b.op(
            FuncBuilder::ENTRY,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: p,
                ty: t_ref_slice,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(len)));
        b.finish()
    };

    // Positive caller: calls `get_ok`, forwards `s` to `use_flat_slice`, reads `s.$l`, AND
    // returns a derived subslice `&s[1..]`. `get_ok` MUST still flatten as `FlatResultKind::Slice`.
    let caller_ok = {
        let mut b = FuncBuilder::new(id_caller_ok, signature(vec![t_ref_slice], t_ref_slice));
        let p = b.param(t_ref_slice, NO_ORIGIN);
        let s = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_get_ok,
                    link_name: s_get_ok,
                },
                args: vec![p],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_ref_slice,
            NO_ORIGIN,
        );
        let _n = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_use_slice,
                    link_name: s_use_slice,
                },
                args: vec![s],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U32,
            NO_ORIGIN,
        );
        let _len = b.op(
            FuncBuilder::ENTRY,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s,
                ty: t_ref_slice,
            },
            U32,
            NO_ORIGIN,
        );
        let sub = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(s),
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
            t_ref_slice,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sub)));
        b.finish()
    };

    // Negative caller: returns `s` itself directly without unboxed consumption -> fails closed.
    let caller_bad = {
        let mut b = FuncBuilder::new(id_caller_bad, signature(vec![t_ref_slice], t_ref_slice));
        let p = b.param(t_ref_slice, NO_ORIGIN);
        let s = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_get_bad,
                    link_name: s_get_bad,
                },
                args: vec![p],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_ref_slice,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s)));
        b.finish()
    };

    let mk_item = |name: &str, id: ItemId, sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            Arc::clone(&shared),
        );
        it
    };

    let table = BTreeMap::from([
        (
            JsName::new("get_slice_sub".to_owned()),
            mk_item("get_slice_sub", id_get_ok, get_ok.sig.clone(), false, &[]),
        ),
        (
            JsName::new("get_slice_root_esc".to_owned()),
            mk_item(
                "get_slice_root_esc",
                id_get_bad,
                get_bad.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::new("use_flat_slice".to_owned()),
            mk_item(
                "use_flat_slice",
                id_use_slice,
                use_slice_fn.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::new("caller_ok".to_owned()),
            mk_item(
                "caller_ok",
                id_caller_ok,
                caller_ok.sig.clone(),
                true,
                &["get_slice_sub", "use_flat_slice"],
            ),
        ),
        (
            JsName::new("caller_bad".to_owned()),
            mk_item(
                "caller_bad",
                id_caller_bad,
                caller_bad.sig.clone(),
                true,
                &["get_slice_root_esc"],
            ),
        ),
    ]);
    let funcs = BTreeMap::from([
        (JsName::new("get_slice_sub".to_owned()), Ok(get_ok)),
        (JsName::new("get_slice_root_esc".to_owned()), Ok(get_bad)),
        (JsName::new("use_flat_slice".to_owned()), Ok(use_slice_fn)),
        (JsName::new("caller_ok".to_owned()), Ok(caller_ok)),
        (JsName::new("caller_bad".to_owned()), Ok(caller_bad)),
    ]);
    let speed_opts = Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let plan = plan_excluding(&table, &funcs, &speed_opts, &BTreeSet::new());

    let ok_sig = plan
        .call_signature(id_get_ok)
        .expect("get_slice_sub must flatten even when caller returns a derived subslice");
    assert!(
        ok_sig.result.as_ref().is_some_and(FlatResult::is_slice),
        "expected FlatResultKind::Slice on get_slice_sub, got {:?}",
        ok_sig.result
    );
    assert!(
        plan.call_signature(id_get_bad)
            .and_then(|s| s.result.as_ref())
            .is_none(),
        "get_slice_root_esc whose caller escapes the root slice directly must fail closed"
    );
}

#[test]
fn unbox_scalar_ref_cells_unboxes_transparent_rc_field_projection_and_rejects_mutable_field_store()
{
    use crate::jir::types::TransparentField;

    let mut interns = Interns::new();
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    let t_rc = TypeId(700);
    let t_wrap = TypeId(701);
    let t_ref_wrap = TypeId(702);
    let t_ref_rc = TypeId(703);

    let rc_name = interns.intern_str("Rc");
    let f0_name = interns.intern_str("0");
    let wrap_name = interns.intern_str("Node");

    interns.types.insert(TypeDescriptor {
        id: t_rc,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 700,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rc_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts::plain(t_rc),
    });
    let mut wrap_facts = JsFacts::plain(t_wrap);
    wrap_facts.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_rc,
    });
    interns.types.insert(TypeDescriptor {
        id: t_wrap,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 701,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: wrap_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f0_name),
                    ty: t_rc,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: wrap_facts,
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_wrap,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_wrap,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(t_ref_wrap)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_rc,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_rc,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(t_ref_rc)
        },
    });

    // Positive: read-only `[Proj::Deref, Proj::Field { field: 0, ty: t_rc }]` unboxes `cell` and
    // rewrites `Deref(fv)` to `CellLoad(cell)` + `Field(0)`.
    let mut f_ok = {
        let mut b = FuncBuilder::new(item(710), signature(vec![t_wrap], t_rc));
        let p = b.param(t_wrap, NO_ORIGIN);
        let cell = b.cell(t_wrap, true, NO_ORIGIN);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), NO_ORIGIN);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell, v: p },
            NO_ORIGIN,
        );
        let rv = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_wrap,
            NO_ORIGIN,
        );
        let fv = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(rv),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: t_rc }],
                mutable: false,
            },
            t_ref_rc,
            NO_ORIGIN,
        );
        let loaded = b.op(FuncBuilder::ENTRY, OpKind::Deref(fv), t_rc, NO_ORIGIN);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(loaded)));
        b.finish()
    };
    unbox_scalar_ref_cells(&mut f_ok, &interns.types);
    f_ok.verify(&interns.types)
        .expect("unboxed transparent Rc field projection must verify");
    assert!(
        !f_ok.cells[CellId(0)].boxed,
        "transparent Rc wrapper cell must unbox when field 0 is only projected read-only"
    );

    // Negative: mutable store through field-0 view must fail closed and keep the cell boxed.
    let mut f_mut = {
        let mut b = FuncBuilder::new(item(711), signature(vec![t_wrap, t_rc], t_rc));
        let p = b.param(t_wrap, NO_ORIGIN);
        let new_rc = b.param(t_rc, NO_ORIGIN);
        let cell = b.cell(t_wrap, true, NO_ORIGIN);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), NO_ORIGIN);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell, v: p },
            NO_ORIGIN,
        );
        let rv = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            t_ref_wrap,
            NO_ORIGIN,
        );
        let fv = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(rv),
                path: vec![Proj::Deref, Proj::Field { field: 0, ty: t_rc }],
                mutable: true,
            },
            t_ref_rc,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: fv, v: new_rc },
            NO_ORIGIN,
        );
        let loaded = b.op(FuncBuilder::ENTRY, OpKind::Deref(fv), t_rc, NO_ORIGIN);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(loaded)));
        b.finish()
    };
    unbox_scalar_ref_cells(&mut f_mut, &interns.types);
    assert!(
        f_mut.cells[CellId(0)].boxed,
        "mutable transparent Rc field projection must fail closed and stay boxed"
    );
}

#[test]
fn recursive_shape_accepts_transparent_scalar_newtype_field_and_rejects_indirect_transparent() {
    use crate::jir::types::{IntFacts, TransparentField};

    let mut interns = Interns::new();
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    let t_u32 = U32;
    let t_ref_u32 = TypeId(720);
    let t_match_id = TypeId(721);
    let t_pair = TypeId(722);
    let t_ind_inner = TypeId(723);
    let t_ind_wrap = TypeId(724);
    let t_bad_pair = TypeId(725);

    interns.types.insert(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(t_u32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_u32,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_u32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(t_ref_u32)
        },
    });
    let f0 = interns.intern_str("0");
    let f1 = interns.intern_str("1");
    let match_id_name = interns.intern_str("MatchId");
    let pair_name = interns.intern_str("ContentMatch");
    let ind_inner_name = interns.intern_str("IndInner");
    let ind_wrap_name = interns.intern_str("IndWrap");
    let bad_pair_name = interns.intern_str("BadPair");

    let mut mid_facts = JsFacts::plain(t_match_id);
    mid_facts.peeled = t_u32;
    mid_facts.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_u32,
    });
    interns.types.insert(TypeDescriptor {
        id: t_match_id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 721,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: match_id_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f0),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: mid_facts,
    });
    let mut pair_facts = JsFacts::plain(t_pair);
    pair_facts.is_indirect = true;
    interns.types.insert(TypeDescriptor {
        id: t_pair,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 722,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: pair_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f0),
                        ty: t_ref_u32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f1),
                        ty: t_match_id,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, align4),
        js: pair_facts,
    });

    let shape = recursive_shape(&interns.types, t_pair)
        .expect("2-field Copy struct with Slot ref + transparent scalar newtype must flatten");
    assert_eq!(shape.root.fields(), 3);

    // Negative: indirect transparent wrapper field must NOT flatten as a direct scalar leaf.
    let mut ind_inner_facts = JsFacts::plain(t_ind_inner);
    ind_inner_facts.is_indirect = true;
    interns.types.insert(TypeDescriptor {
        id: t_ind_inner,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 723,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: ind_inner_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f0),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: ind_inner_facts,
    });
    let mut ind_wrap_facts = JsFacts::plain(t_ind_wrap);
    ind_wrap_facts.is_indirect = true;
    ind_wrap_facts.peeled = t_ind_inner;
    ind_wrap_facts.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_ind_inner,
    });
    interns.types.insert(TypeDescriptor {
        id: t_ind_wrap,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 724,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: ind_wrap_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f0),
                    ty: t_ind_inner,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: ind_wrap_facts,
    });
    let mut bad_pair_facts = JsFacts::plain(t_bad_pair);
    bad_pair_facts.is_indirect = true;
    interns.types.insert(TypeDescriptor {
        id: t_bad_pair,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 725,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: bad_pair_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f0),
                        ty: t_ref_u32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f1),
                        ty: t_ind_wrap,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, align4),
        js: bad_pair_facts,
    });
    assert!(
        recursive_shape(&interns.types, t_bad_pair).is_none(),
        "indirect transparent wrapper field must fail closed in recursive_shape"
    );
}

#[test]
fn shared_scalar_ref_flattens_with_diverging_panic_call_and_rejects_returning_effect_call() {
    use std::sync::Arc;

    use crate::item::LinkJir;
    use crate::jir::semantic::{BasicBlock, CallSemantic, Terminator};
    use crate::jir::summary::{ItemSummary, PhysicalSummary};
    use crate::jir::types::IntFacts;
    use crate::jir::{Body, FnBody};

    let mut interns = Interns::new();
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    let t_u32 = U32;
    let t_ref_u32 = TypeId(740);
    let t_unit = TypeId(741);

    interns.types.insert(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(t_u32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_u32,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_u32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(t_ref_u32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(t_unit),
    });

    let id_panic = item(750);
    let id_cmp_ok = item(751);
    let id_cmp_bad = item(752);
    let id_caller = item(753);

    let panic_name = interns.intern_str("panic_helper");
    let cmp_ok_name = interns.intern_str("cmp_with_panic");
    let cmp_bad_name = interns.intern_str("cmp_with_effect");
    let panic_block_bytes = interns.intern_bytes(b"throw new Error('oob');");

    // Diverging panic helper (contains Host op so Effects marks it Purity::Effect!).
    let panic_fn = {
        let mut b = FuncBuilder::new(id_panic, signature(vec![], t_unit));
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload: HostPayload::Block(panic_block_bytes),
                args: Vec::new(),
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        b.finish()
    };
    panic_fn.verify(&interns.types).unwrap();

    // Positive: read-only `&u32` callee with diverging panic call before `RTerm::Unreachable`.
    let cmp_ok = {
        let mut b = FuncBuilder::new(id_cmp_ok, signature(vec![t_ref_u32], t_u32));
        let p = b.param(t_ref_u32, NO_ORIGIN);
        let bb_ok = b.block();
        let bb_oob = b.block();
        let v = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), t_u32, NO_ORIGIN);
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: v,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(0, bb_oob)],
                default: BlockTarget::bare(bb_ok),
            },
        );
        b.effect(
            bb_oob,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_panic,
                    link_name: panic_name,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(bb_oob, RTerm::Unreachable);
        b.terminate(bb_ok, RTerm::Return(Some(v)));
        b.finish()
    };
    cmp_ok.verify(&interns.types).unwrap();

    // Negative: `&u32` callee calling an effectful helper on a RETURNING path must fail closed!
    let cmp_bad = {
        let mut b = FuncBuilder::new(id_cmp_bad, signature(vec![t_ref_u32], t_u32));
        let p = b.param(t_ref_u32, NO_ORIGIN);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_panic,
                    link_name: panic_name,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        let v = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), t_u32, NO_ORIGIN);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
        b.finish()
    };
    cmp_bad.verify(&interns.types).unwrap();

    let caller = {
        let mut b = FuncBuilder::new(id_caller, signature(vec![t_u32], t_u32));
        let x = b.param(t_u32, NO_ORIGIN);
        let cell = b.cell(t_u32, true, NO_ORIGIN);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), NO_ORIGIN);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell, v: x },
            NO_ORIGIN,
        );
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_u32,
            NO_ORIGIN,
        );
        let a = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_cmp_ok,
                    link_name: cmp_ok_name,
                },
                args: vec![r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        let _c = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_cmp_bad,
                    link_name: cmp_bad_name,
                },
                args: vec![r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        let _u = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            t_unit,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(a)));
        b.finish()
    };
    caller.verify(&interns.types).unwrap();

    let shared = Arc::new(interns);
    let mk_item = |name: &str, id: ItemId, sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            Arc::clone(&shared),
        );
        it
    };
    let table = BTreeMap::from([
        (
            JsName::new("panic_helper".to_owned()),
            mk_item("panic_helper", id_panic, panic_fn.sig.clone(), false, &[]),
        ),
        (
            JsName::new("cmp_with_panic".to_owned()),
            mk_item(
                "cmp_with_panic",
                id_cmp_ok,
                cmp_ok.sig.clone(),
                false,
                &["panic_helper"],
            ),
        ),
        (
            JsName::new("cmp_with_effect".to_owned()),
            mk_item(
                "cmp_with_effect",
                id_cmp_bad,
                cmp_bad.sig.clone(),
                false,
                &["panic_helper"],
            ),
        ),
        (
            JsName::new("caller".to_owned()),
            mk_item(
                "caller",
                id_caller,
                caller.sig.clone(),
                true,
                &["cmp_with_panic", "cmp_with_effect"],
            ),
        ),
    ]);
    let funcs = BTreeMap::from([
        (JsName::new("panic_helper".to_owned()), Ok(panic_fn)),
        (JsName::new("cmp_with_panic".to_owned()), Ok(cmp_ok)),
        (JsName::new("cmp_with_effect".to_owned()), Ok(cmp_bad)),
        (JsName::new("caller".to_owned()), Ok(caller)),
    ]);
    let speed_opts = Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let plan = plan_excluding(&table, &funcs, &speed_opts, &BTreeSet::new());

    assert!(
        plan.call_signature(id_cmp_ok)
            .and_then(|sig| sig.params.first())
            .and_then(Option::as_ref)
            .is_some_and(|p| p.is_scalar_ref() && !p.mutable()),
        "read-only &u32 callee with diverging panic call must flatten ScalarRef {{ Shared }}"
    );
    assert!(
        plan.call_signature(id_cmp_bad).is_none(),
        "&u32 callee with returning effectful call must fail closed"
    );
}

#[test]
fn shared_scalar_ref_flattens_with_read_only_std_ops_and_cross_partition_read_callee_and_fails_closed(
) {
    use std::sync::Arc;

    use crate::analysis::callgraph;
    use crate::analysis::effects::{self, EffectsOptions};
    use crate::analysis::reach::InterceptedOpPolicy;
    use crate::item::LinkJir;
    use crate::jir::semantic::{BasicBlock, CallSemantic, StandardOperation, Terminator};
    use crate::jir::summary::{ItemSummary, PhysicalSummary};
    use crate::jir::types::IntFacts;
    use crate::jir::{Body, FnBody};

    let mut interns = Interns::new();
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    let t_u32 = U32;
    let t_ref_u32 = TypeId(760);
    let t_unit = TypeId(761);

    interns.types.insert(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(t_u32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_ref_u32,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_u32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(t_ref_u32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(t_unit),
    });

    let id_panic = item(770);
    let id_std_stub = item(771);
    let id_ext_read = item(772);
    let id_ext_effect = item(773);
    let id_ext_missing = item(774);
    let id_cmp_ok = item(775);
    let id_cmp_push = item(776);
    let id_cmp_drop = item(777);
    let id_cmp_clone = item(778);
    let id_cmp_ext_eff = item(779);
    let id_cmp_ext_miss = item(780);
    let id_caller = item(781);

    let s_panic = interns.intern_str("panic_helper");
    let s_std_stub = interns.intern_str("std_op_stub");
    let s_ext_read = interns.intern_str("ext_read_helper");
    let s_ext_effect = interns.intern_str("ext_effect_helper");
    let s_ext_missing = interns.intern_str("ext_missing_helper");
    let s_cmp_ok = interns.intern_str("cmp_ok_std_and_ext_read");
    let s_cmp_push = interns.intern_str("cmp_bad_vec_push");
    let s_cmp_drop = interns.intern_str("cmp_bad_rc_drop");
    let s_cmp_clone = interns.intern_str("cmp_bad_rc_clone");
    let s_cmp_ext_eff = interns.intern_str("cmp_bad_ext_eff");
    let s_cmp_ext_miss = interns.intern_str("cmp_bad_ext_miss");
    let host_bytes = interns.intern_bytes(b"throw new Error('oob');");

    let panic_fn = {
        let mut b = FuncBuilder::new(id_panic, signature(vec![], t_unit));
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload: HostPayload::Block(host_bytes),
                args: Vec::new(),
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        b.finish()
    };
    let ext_read_fn = {
        let mut b = FuncBuilder::new(id_ext_read, signature(vec![t_u32], t_u32));
        let x = b.param(t_u32, NO_ORIGIN);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x)));
        b.finish()
    };
    let ext_effect_fn = {
        let mut b = FuncBuilder::new(id_ext_effect, signature(vec![t_u32], t_u32));
        let x = b.param(t_u32, NO_ORIGIN);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload: HostPayload::Block(host_bytes),
                args: Vec::new(),
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x)));
        b.finish()
    };

    // Positive: `&u32` callee invoking read-only `StandardOperation::{NativeVecAsSlice,
    // NativeRcDeref}`, a cross-partition `Purity::Read` direct callee (`ext_read_helper`, absent
    // from partition-local `part_funcs` and known only via `precomputed_effects`), plus a
    // diverging panic call before `RTerm::Unreachable`.
    let cmp_ok = {
        let mut b = FuncBuilder::new(id_cmp_ok, signature(vec![t_ref_u32], t_u32));
        let p = b.param(t_ref_u32, NO_ORIGIN);
        let bb_ok = b.block();
        let bb_oob = b.block();
        let v = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), t_u32, NO_ORIGIN);
        let v1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_std_stub,
                    link_name: s_std_stub,
                },
                args: vec![v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            t_u32,
            NO_ORIGIN,
        );
        let v2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_std_stub,
                    link_name: s_std_stub,
                },
                args: vec![v1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
            },
            t_u32,
            NO_ORIGIN,
        );
        let v3 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_ext_read,
                    link_name: s_ext_read,
                },
                args: vec![v2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: v3,
                scrut_ty: t_u32,
                cases: vec![SwitchCase::bare(0, bb_oob)],
                default: BlockTarget::bare(bb_ok),
            },
        );
        b.effect(
            bb_oob,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_panic,
                    link_name: s_panic,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        b.terminate(bb_oob, RTerm::Unreachable);
        b.terminate(bb_ok, RTerm::Return(Some(v3)));
        b.finish()
    };

    let mk_bad_std = |id: ItemId, std_op: StandardOperation| {
        let mut b = FuncBuilder::new(id, signature(vec![t_ref_u32], t_u32));
        let p = b.param(t_ref_u32, NO_ORIGIN);
        let v = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), t_u32, NO_ORIGIN);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_std_stub,
                    link_name: s_std_stub,
                },
                args: vec![v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(std_op),
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        b.finish()
    };
    let mk_bad_ext = |id: ItemId, target_id: ItemId, target_sym: StrId| {
        let mut b = FuncBuilder::new(id, signature(vec![t_ref_u32], t_u32));
        let p = b.param(t_ref_u32, NO_ORIGIN);
        let v = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), t_u32, NO_ORIGIN);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: target_id,
                    link_name: target_sym,
                },
                args: vec![v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            t_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        b.finish()
    };

    let cmp_push = mk_bad_std(id_cmp_push, StandardOperation::NativeVecPush);
    let cmp_drop = mk_bad_std(id_cmp_drop, StandardOperation::NativeRcDrop);
    let cmp_clone = mk_bad_std(id_cmp_clone, StandardOperation::NativeRcClone);
    let cmp_ext_eff = mk_bad_ext(id_cmp_ext_eff, id_ext_effect, s_ext_effect);
    let cmp_ext_miss = mk_bad_ext(id_cmp_ext_miss, id_ext_missing, s_ext_missing);

    let caller = {
        let mut b = FuncBuilder::new(id_caller, signature(vec![t_u32], t_u32));
        let x = b.param(t_u32, NO_ORIGIN);
        let cell = b.cell(t_u32, true, NO_ORIGIN);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), NO_ORIGIN);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell, v: x },
            NO_ORIGIN,
        );
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_u32,
            NO_ORIGIN,
        );
        let mut last = x;
        for (cid, cname) in [
            (id_cmp_ok, s_cmp_ok),
            (id_cmp_push, s_cmp_push),
            (id_cmp_drop, s_cmp_drop),
            (id_cmp_clone, s_cmp_clone),
            (id_cmp_ext_eff, s_cmp_ext_eff),
            (id_cmp_ext_miss, s_cmp_ext_miss),
        ] {
            last = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: cid,
                        link_name: cname,
                    },
                    args: vec![r],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                t_u32,
                NO_ORIGIN,
            );
        }
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(last)));
        b.finish()
    };

    for f in [
        &panic_fn,
        &ext_read_fn,
        &ext_effect_fn,
        &cmp_ok,
        &cmp_push,
        &cmp_drop,
        &cmp_clone,
        &cmp_ext_eff,
        &cmp_ext_miss,
        &caller,
    ] {
        f.verify(&interns.types).unwrap();
    }

    let shared = Arc::new(interns);
    let mk_item = |name: &str, id: ItemId, sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            Arc::clone(&shared),
        );
        it
    };

    let table = BTreeMap::from([
        (
            JsName::from("panic_helper"),
            mk_item("panic_helper", id_panic, panic_fn.sig.clone(), false, &[]),
        ),
        (
            JsName::from("ext_read_helper"),
            mk_item(
                "ext_read_helper",
                id_ext_read,
                ext_read_fn.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::from("ext_effect_helper"),
            mk_item(
                "ext_effect_helper",
                id_ext_effect,
                ext_effect_fn.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::from("cmp_ok_std_and_ext_read"),
            mk_item(
                "cmp_ok_std_and_ext_read",
                id_cmp_ok,
                cmp_ok.sig.clone(),
                false,
                &["panic_helper", "ext_read_helper"],
            ),
        ),
        (
            JsName::from("cmp_bad_vec_push"),
            mk_item(
                "cmp_bad_vec_push",
                id_cmp_push,
                cmp_push.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::from("cmp_bad_rc_drop"),
            mk_item(
                "cmp_bad_rc_drop",
                id_cmp_drop,
                cmp_drop.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::from("cmp_bad_rc_clone"),
            mk_item(
                "cmp_bad_rc_clone",
                id_cmp_clone,
                cmp_clone.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::from("cmp_bad_ext_eff"),
            mk_item(
                "cmp_bad_ext_eff",
                id_cmp_ext_eff,
                cmp_ext_eff.sig.clone(),
                false,
                &["ext_effect_helper"],
            ),
        ),
        (
            JsName::from("cmp_bad_ext_miss"),
            mk_item(
                "cmp_bad_ext_miss",
                id_cmp_ext_miss,
                cmp_ext_miss.sig.clone(),
                false,
                &["ext_missing_helper"],
            ),
        ),
        (
            JsName::from("caller"),
            mk_item(
                "caller",
                id_caller,
                caller.sig.clone(),
                true,
                &[
                    "cmp_ok_std_and_ext_read",
                    "cmp_bad_vec_push",
                    "cmp_bad_rc_drop",
                    "cmp_bad_rc_clone",
                    "cmp_bad_ext_eff",
                    "cmp_bad_ext_miss",
                ],
            ),
        ),
    ]);

    // Precompute whole-program effects across BOTH partitions (including `ext_read_helper` and
    // `ext_effect_helper`, while leaving `ext_missing_helper` absent).
    let whole_funcs: BTreeMap<JsName, Result<&Func, Decline>> = BTreeMap::from([
        (JsName::from("panic_helper"), Ok(&panic_fn)),
        (JsName::from("ext_read_helper"), Ok(&ext_read_fn)),
        (JsName::from("ext_effect_helper"), Ok(&ext_effect_fn)),
        (JsName::from("cmp_ok_std_and_ext_read"), Ok(&cmp_ok)),
        (JsName::from("cmp_bad_vec_push"), Ok(&cmp_push)),
        (JsName::from("cmp_bad_rc_drop"), Ok(&cmp_drop)),
        (JsName::from("cmp_bad_rc_clone"), Ok(&cmp_clone)),
        (JsName::from("cmp_bad_ext_eff"), Ok(&cmp_ext_eff)),
        (JsName::from("cmp_bad_ext_miss"), Ok(&cmp_ext_miss)),
        (JsName::from("caller"), Ok(&caller)),
    ]);
    let whole_interns: BTreeMap<JsName, &Interns> = whole_funcs
        .keys()
        .map(|k| (k.clone(), shared.as_ref()))
        .collect();
    let whole_graph = callgraph::build(&whole_funcs, &whole_interns);
    let precomputed = effects::compute_with_options(
        &whole_funcs,
        &whole_interns,
        &whole_graph,
        EffectsOptions {
            has_custom_allocator: false,
            has_unwinding_panic: false,
        },
    );

    // Partition-local `part_funcs` omits `ext_read_helper` and `ext_effect_helper` (they live in a
    // sibling ThinLTO partition!), forcing `callee_is_read_only_modulo_diverging_panics` to rely
    // on `precomputed` for cross-partition callees.
    let part_funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
        (JsName::from("panic_helper"), Ok(panic_fn)),
        (JsName::from("cmp_ok_std_and_ext_read"), Ok(cmp_ok)),
        (JsName::from("cmp_bad_vec_push"), Ok(cmp_push)),
        (JsName::from("cmp_bad_rc_drop"), Ok(cmp_drop)),
        (JsName::from("cmp_bad_rc_clone"), Ok(cmp_clone)),
        (JsName::from("cmp_bad_ext_eff"), Ok(cmp_ext_eff)),
        (JsName::from("cmp_bad_ext_miss"), Ok(cmp_ext_miss)),
        (JsName::from("caller"), Ok(caller)),
    ]);
    let part_owned: BTreeSet<JsName> = part_funcs.keys().cloned().collect();
    let local_only: BTreeSet<JsName> = [
        "panic_helper",
        "cmp_ok_std_and_ext_read",
        "cmp_bad_vec_push",
        "cmp_bad_rc_drop",
        "cmp_bad_rc_clone",
        "cmp_bad_ext_eff",
        "cmp_bad_ext_miss",
    ]
    .into_iter()
    .map(JsName::from)
    .collect();
    let speed_opts = Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let excluded = BTreeSet::new();
    let sentinel = JsName::from("$se");
    let plan = AbiPlan::plan_partition_local(
        AbiPlan::input(
            &table,
            &part_funcs,
            &speed_opts,
            &excluded,
            InterceptedOpPolicy::baseline(),
        )
        .with_precomputed_effects(Some(&precomputed)),
        AbiPlan::partition_scope(&part_owned, &local_only, "$r", &sentinel),
    );

    assert!(
        plan.call_signature(id_cmp_ok)
            .and_then(|sig| sig.params.first())
            .and_then(Option::as_ref)
            .is_some_and(|p| p.is_scalar_ref() && !p.mutable()),
        "read-only NativeVecAsSlice + NativeRcDeref + cross-partition Purity::Read callee + diverging panic must flatten ScalarRef {{ Shared }}"
    );
    for (bad_id, label) in [
        (id_cmp_push, "NativeVecPush"),
        (id_cmp_drop, "NativeRcDrop"),
        (id_cmp_clone, "NativeRcClone"),
        (id_cmp_ext_eff, "cross-partition Purity::Effect callee"),
        (id_cmp_ext_miss, "unknown cross-partition callee"),
    ] {
        assert!(
            plan.call_signature(bad_id).is_none(),
            "&u32 callee calling {label} must fail closed"
        );
    }
}

#[test]
fn dead_caller_loc_stripped_and_flattened_in_whole_program_and_partition_local() {
    use crate::analysis::reach::InterceptedOpPolicy;
    use crate::item::LinkJir;
    use crate::jir::repr::{CarrierPolicy, PreAbi, VerifiedFunc};
    use crate::jir::semantic::{BasicBlock, BinaryOp, Body, CallSemantic, FnBody, Terminator};
    use crate::jir::summary::{ItemSummary, PhysicalSummary};
    use std::sync::Arc;

    let mut ins = interns();
    let s_dead = ins.intern_str("dead_tracked");
    let s_live = ins.intern_str("live_tracked");
    let s_fwd = ins.intern_str("fwd_tracked");
    let s_caller_loc = ins.intern_str("caller_location");

    let id_dead = item(910);
    let id_live = item(911);
    let id_fwd = item(912);
    let id_caller = item(913);

    let tracked_sig = Signature {
        arguments: vec![PAIR],
        result: U32,
        abi: AbiSignature {
            parameters: 2,
            caller_location: true,
            ..AbiSignature::default()
        },
    };

    // 1. `dead_tracked(p: (u32, u32), $loc) -> u32`: trailing `$loc` is completely unused.
    let f_dead = {
        let mut b = FuncBuilder::new(id_dead, tracked_sig.clone());
        let p = b.param(PAIR, NO_ORIGIN);
        let _loc = b.param(U32, NO_ORIGIN);
        let f0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        let f1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p,
                variant: None,
                field: 1,
            },
            U32,
            NO_ORIGIN,
        );
        let sum = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: f0,
                r: f1,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
        b.finish()
    };

    // 2. `live_tracked(p: (u32, u32), $loc) -> u32`: invokes `caller_location` intrinsic.
    let f_live = {
        let mut b = FuncBuilder::new(id_live, tracked_sig.clone());
        let p = b.param(PAIR, NO_ORIGIN);
        let _loc = b.param(U32, NO_ORIGIN);
        let _cl = b.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: s_caller_loc,
                types: Vec::new(),
                fallback: None,
                args: Vec::new(),
                track_caller: CallerLocation::Forward,
            },
            U32,
            NO_ORIGIN,
        );
        let f0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p,
                variant: None,
                field: 0,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(f0)));
        b.finish()
    };

    // 3. `fwd_tracked(p: (u32, u32), $loc) -> u32`: forwards `$loc` to `live_tracked`.
    let f_fwd = {
        let mut b = FuncBuilder::new(id_fwd, tracked_sig);
        let p = b.param(PAIR, NO_ORIGIN);
        let _loc = b.param(U32, NO_ORIGIN);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_live,
                    link_name: s_live,
                },
                args: vec![p],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::Forward,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        b.finish()
    };

    // 4. Exported `caller(p: (u32, u32)) -> u32` calling all three.
    let f_caller = {
        let mut b = FuncBuilder::new(id_caller, signature(vec![PAIR], U32));
        let p = b.param(PAIR, NO_ORIGIN);
        let c1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_dead,
                    link_name: s_dead,
                },
                args: vec![p],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            U32,
            NO_ORIGIN,
        );
        let c2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_live,
                    link_name: s_live,
                },
                args: vec![p],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            U32,
            NO_ORIGIN,
        );
        let c3 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_fwd,
                    link_name: s_fwd,
                },
                args: vec![p],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            U32,
            NO_ORIGIN,
        );
        let s1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: c1,
                r: c2,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let s2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s1,
                r: c3,
                ty: U32,
            },
            U32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s2)));
        b.finish()
    };

    for f in [&f_dead, &f_live, &f_fwd, &f_caller] {
        f.verify(&ins.types).unwrap();
    }

    let shared = Arc::new(ins);
    let mk_item = |name: &str, id: ItemId, fn_sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: fn_sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            Arc::clone(&shared),
        );
        it
    };

    let table = BTreeMap::from([
        (
            JsName::from("dead_tracked"),
            mk_item("dead_tracked", id_dead, f_dead.sig.clone(), false, &[]),
        ),
        (
            JsName::from("live_tracked"),
            mk_item("live_tracked", id_live, f_live.sig.clone(), false, &[]),
        ),
        (
            JsName::from("fwd_tracked"),
            mk_item(
                "fwd_tracked",
                id_fwd,
                f_fwd.sig.clone(),
                false,
                &["live_tracked"],
            ),
        ),
        (
            JsName::from("caller"),
            mk_item(
                "caller",
                id_caller,
                f_caller.sig.clone(),
                true,
                &["dead_tracked", "live_tracked", "fwd_tracked"],
            ),
        ),
    ]);
    let funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
        (JsName::from("dead_tracked"), Ok(f_dead)),
        (JsName::from("live_tracked"), Ok(f_live)),
        (JsName::from("fwd_tracked"), Ok(f_fwd)),
        (JsName::from("caller"), Ok(f_caller)),
    ]);

    let speed_opts = Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let excluded = BTreeSet::new();

    // Whole-program plan:
    let whole_plan = AbiPlan::plan_with_effects(AbiPlan::input(
        &table,
        &funcs,
        &speed_opts,
        &excluded,
        InterceptedOpPolicy::baseline(),
    ));
    // Partition-local (ThinLTO) plan:
    let part_owned: BTreeSet<JsName> = funcs.keys().cloned().collect();
    let local_only: BTreeSet<JsName> = ["dead_tracked", "live_tracked", "fwd_tracked"]
        .into_iter()
        .map(JsName::from)
        .collect();
    let sentinel = JsName::from("$se");
    let part_plan = AbiPlan::plan_partition_local(
        AbiPlan::input(
            &table,
            &funcs,
            &speed_opts,
            &excluded,
            InterceptedOpPolicy::baseline(),
        ),
        AbiPlan::partition_scope(&part_owned, &local_only, "$r", &sentinel),
    );

    for (label, plan) in [
        ("whole-program", &whole_plan),
        ("partition-local", &part_plan),
    ] {
        assert!(
            plan.is_stripped_caller_loc(id_dead),
            "{label}: dead_tracked must be marked in stripped_caller_loc"
        );
        let sig = plan.call_signature(id_dead).unwrap_or_else(|| {
            panic!("{label}: dead_tracked must flatten once dead $loc is stripped")
        });
        assert_eq!(sig.params.len(), 1);
        assert!(sig.params[0].is_some());
        assert!(
            !plan.is_stripped_caller_loc(id_live) && plan.call_signature(id_live).is_none(),
            "{label}: live_tracked using caller_location intrinsic must fail closed"
        );
        assert!(
            !plan.is_stripped_caller_loc(id_fwd) && plan.call_signature(id_fwd).is_none(),
            "{label}: fwd_tracked forwarding $loc to live_tracked must fail closed"
        );
    }

    // Verified SSA rewrite strips `$loc` from `dead_tracked` and marks caller site `NotTracked`.
    let pre_funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = funcs
        .into_iter()
        .map(|(n, r)| {
            (
                n,
                r.map(|f| {
                    f.into_verified_carriers(&shared.types, CarrierPolicy::BASELINE)
                        .expect("valid PreAbi")
                }),
            )
        })
        .collect();
    let rewritten = part_plan.rewrite_verified(pre_funcs, &table);
    let rw_dead = rewritten[&JsName::from("dead_tracked")]
        .as_ref()
        .expect("rewritten dead_tracked must verify");
    assert!(!rw_dead.sig.abi.caller_location);
    assert_eq!(rw_dead.sig.abi.parameters, 2);
    assert_eq!(rw_dead.params().len(), 2);

    let rw_caller = rewritten[&JsName::from("caller")]
        .as_ref()
        .expect("rewritten caller must verify");
    let mut saw_not_tracked = false;
    for op in rw_caller.blocks[FuncBuilder::ENTRY].all_ops() {
        if let OpKind::Call {
            callee: RCallee::Direct { item, .. },
            track_caller,
            ..
        } = &op.kind
        {
            if *item == id_dead {
                assert_eq!(*track_caller, CallerLocation::NotTracked);
                saw_not_tracked = true;
            }
        }
    }
    assert!(
        saw_not_tracked,
        "caller call site to dead_tracked must be rewritten to NotTracked"
    );
}

#[test]
fn six_variant_tagged_enum_tolerates_escaping_caller_and_immutable_field_borrow() {
    use crate::analysis::reach::InterceptedOpPolicy;
    use crate::item::LinkJir;
    use crate::jir::semantic::{BasicBlock, Body, CallSemantic, FnBody, Terminator};
    use crate::jir::summary::{ItemSummary, PhysicalSummary};
    use mires_object::jir::types::VariantDescriptor;
    use std::sync::Arc;

    let mut ins = interns();
    let ref_u32 = TypeId(601);
    let mut ref_u32_desc = descriptor(
        ref_u32,
        TypeKind::Reference {
            pointee: U32,
            mutable: false,
        },
    );
    ref_u32_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    ins.types.insert(ref_u32_desc);

    let tok_ty = TypeId(602);
    let s_f0 = ins.intern_str("_0");
    let s_f1 = ins.intern_str("_1");
    let mk_var = |ins: &mut Interns, name: &str, discr: i128, fields: &[(StrId, TypeId)]| {
        VariantDescriptor {
            name: ins.intern_str(name),
            fields: IndexVec::from(
                fields
                    .iter()
                    .enumerate()
                    .map(|(i, &(k, ty))| FieldDescriptor {
                        key: FieldKey::Name(k),
                        ty,
                        offset: (i * 4) as u64,
                    })
                    .collect::<Vec<_>>(),
            ),
            logical_discr: discr,
        }
    };
    let variants = vec![
        mk_var(&mut ins, "Eof", 0, &[]),
        mk_var(&mut ins, "Ident", 1, &[(s_f0, U32)]),
        mk_var(&mut ins, "Num", 2, &[(s_f0, U32)]),
        mk_var(&mut ins, "Punct", 3, &[(s_f0, U32)]),
        mk_var(&mut ins, "Span", 4, &[(s_f0, U32), (s_f1, U32)]),
        mk_var(&mut ins, "Kw", 5, &[(s_f0, U32)]),
    ];
    ins.types.insert(TypeDescriptor {
        id: tok_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 602,
            },
            args: Vec::new(),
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
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(tok_ty)
        },
    });
    ins.types
        .set_specialized_enum_repr(tok_ty, SpecializedEnumRepr::IntTag { fieldless: false });

    let s_next = ins.intern_str("next_tok");
    let s_all_esc = ins.intern_str("all_esc_tok");
    let id_next = item(920);
    let id_all_esc = item(921);
    let id_reader = item(922);
    let id_esc = item(923);

    let mk_tok_fn = |id: ItemId| -> Func {
        let mut b = FuncBuilder::new(id, signature(vec![U32], tok_ty));
        let x = b.param(U32, NO_ORIGIN);
        let b0 = b.block();
        let b1 = b.block();
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: x,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, b0)],
                default: BlockTarget::bare(b1),
            },
        );
        let eof = b.op(
            b0,
            OpKind::Aggregate {
                ty: tok_ty,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            tok_ty,
            NO_ORIGIN,
        );
        b.terminate(b0, RTerm::Return(Some(eof)));
        let ident = b.op(
            b1,
            OpKind::Aggregate {
                ty: tok_ty,
                variant: 1,
                active_field: None,
                fields: vec![x],
            },
            tok_ty,
            NO_ORIGIN,
        );
        b.terminate(b1, RTerm::Return(Some(ident)));
        b.finish()
    };

    let f_next = mk_tok_fn(id_next);
    let f_all_esc = mk_tok_fn(id_all_esc);

    // Unboxed caller using `if let Token6::Ident(ref x) = next_tok(n)` (immutable BorrowView + Deref).
    let f_reader = {
        let mut b = FuncBuilder::new(id_reader, signature(vec![U32], U32));
        let x = b.param(U32, NO_ORIGIN);
        let tok = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_next,
                    link_name: s_next,
                },
                args: vec![x],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            tok_ty,
            NO_ORIGIN,
        );
        let d = b.op(
            FuncBuilder::ENTRY,
            OpKind::Discriminant(tok),
            U32,
            NO_ORIGIN,
        );
        let b_ident = b.block();
        let b_other = b.block();
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: d,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(1, b_ident)],
                default: BlockTarget::bare(b_other),
            },
        );
        let field_ref = b.op(
            b_ident,
            OpKind::BorrowView {
                root: Root::Value(tok),
                path: vec![
                    Proj::Downcast { variant: 1 },
                    Proj::Field { field: 0, ty: U32 },
                ],
                mutable: false,
            },
            ref_u32,
            NO_ORIGIN,
        );
        let val = b.op(b_ident, OpKind::Deref(field_ref), U32, NO_ORIGIN);
        b.terminate(b_ident, RTerm::Return(Some(val)));
        b.terminate(b_other, RTerm::Return(Some(x)));
        b.finish()
    };

    // Exported escaping caller returning `next_tok(x)` and `all_esc_tok(x)` directly.
    let f_esc = {
        let mut b = FuncBuilder::new(id_esc, signature(vec![U32], tok_ty));
        let x = b.param(U32, NO_ORIGIN);
        let b0 = b.block();
        let b1 = b.block();
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: x,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, b0)],
                default: BlockTarget::bare(b1),
            },
        );
        let r0 = b.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_next,
                    link_name: s_next,
                },
                args: vec![x],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            tok_ty,
            NO_ORIGIN,
        );
        b.terminate(b0, RTerm::Return(Some(r0)));
        let r1 = b.op(
            b1,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_all_esc,
                    link_name: s_all_esc,
                },
                args: vec![x],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            tok_ty,
            NO_ORIGIN,
        );
        b.terminate(b1, RTerm::Return(Some(r1)));
        b.finish()
    };

    for f in [&f_next, &f_all_esc, &f_reader, &f_esc] {
        f.verify(&ins.types).unwrap();
    }

    let shared = Arc::new(ins);
    let mk_item = |name: &str, id: ItemId, fn_sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: fn_sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            Arc::clone(&shared),
        );
        it
    };

    let table = BTreeMap::from([
        (
            JsName::from("next_tok"),
            mk_item("next_tok", id_next, f_next.sig.clone(), false, &[]),
        ),
        (
            JsName::from("all_esc_tok"),
            mk_item("all_esc_tok", id_all_esc, f_all_esc.sig.clone(), false, &[]),
        ),
        (
            JsName::from("reader"),
            mk_item(
                "reader",
                id_reader,
                f_reader.sig.clone(),
                true,
                &["next_tok"],
            ),
        ),
        (
            JsName::from("esc"),
            mk_item(
                "esc",
                id_esc,
                f_esc.sig.clone(),
                true,
                &["next_tok", "all_esc_tok"],
            ),
        ),
    ]);
    let funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
        (JsName::from("next_tok"), Ok(f_next)),
        (JsName::from("all_esc_tok"), Ok(f_all_esc)),
        (JsName::from("reader"), Ok(f_reader)),
        (JsName::from("esc"), Ok(f_esc)),
    ]);
    let speed_opts = Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let plan = AbiPlan::plan_with_effects(AbiPlan::input(
        &table,
        &funcs,
        &speed_opts,
        &BTreeSet::new(),
        InterceptedOpPolicy::baseline(),
    ));

    let sig = plan.call_signature(id_next).expect(
        "6-variant Token6 with 1 unboxed BorrowView caller + 1 escaping caller must flatten",
    );
    let tagged = sig
        .result
        .as_ref()
        .and_then(|r| r.tagged())
        .expect("6-variant Token6 must select FlatResultKind::Tagged");
    assert!(
        tagged.is_small_virtual_enum(&shared.types),
        "6-variant IntTag enum must qualify for VirtualTagged"
    );
    assert!(
        plan.call_signature(id_all_esc).is_none(),
        "6-variant enum whose only caller escapes must fail closed"
    );
}

#[test]
fn by_value_opt_ref_allows_internal_phi_join_with_local_none() {
    use crate::analysis::reach::InterceptedOpPolicy;
    use crate::item::LinkJir;
    use crate::jir::semantic::{BasicBlock, Body, CallSemantic, FnBody, Terminator};
    use crate::jir::summary::{ItemSummary, PhysicalSummary};
    use mires_object::jir::types::VariantDescriptor;
    use std::sync::Arc;

    let mut ins = interns();
    let ref_u32 = TypeId(701);
    let mut ref_u32_desc = descriptor(
        ref_u32,
        TypeKind::Reference {
            pointee: U32,
            mutable: false,
        },
    );
    ref_u32_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    ins.types.insert(ref_u32_desc);

    let none_name = ins.intern_str("None");
    let some_name = ins.intern_str("Some");
    let f0_name = ins.intern_str("0");
    let opt_ref_u32 = TypeId(702);
    ins.types.insert(TypeDescriptor {
        id: opt_ref_u32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 702,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: none_name,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: some_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: ref_u32,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(opt_ref_u32)
        },
    });
    ins.types.set_specialized_enum_repr(
        opt_ref_u32,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    let s_lookup = ins.intern_str("lookup_opt");
    let id_lookup = item(930);
    let id_caller = item(931);

    let f_lookup = {
        let mut b = FuncBuilder::new(id_lookup, signature(vec![ref_u32], opt_ref_u32));
        let p = b.param(ref_u32, NO_ORIGIN);
        let some = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: opt_ref_u32,
                variant: 1,
                active_field: None,
                fields: vec![p],
            },
            opt_ref_u32,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(some)));
        b.finish()
    };

    // Caller joins `lookup_opt(p)` with a local `None` across a block param `Phi` and derefs.
    let f_caller = {
        let mut b = FuncBuilder::new(id_caller, signature(vec![U32, ref_u32], U32));
        let cond = b.param(U32, NO_ORIGIN);
        let p = b.param(ref_u32, NO_ORIGIN);
        let b_call = b.block();
        let b_none = b.block();
        let b_join = b.block();
        let b_some = b.block();
        let b_done = b.block();
        let phi = b.block_param(b_join, opt_ref_u32, NO_ORIGIN);
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(0, b_none)],
                default: BlockTarget::bare(b_call),
            },
        );
        let call_res = b.op(
            b_call,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_lookup,
                    link_name: s_lookup,
                },
                args: vec![p],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            opt_ref_u32,
            NO_ORIGIN,
        );
        b.terminate(
            b_call,
            RTerm::Goto(BlockTarget::new(b_join, vec![call_res])),
        );
        let none_val = b.op(
            b_none,
            OpKind::Aggregate {
                ty: opt_ref_u32,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            opt_ref_u32,
            NO_ORIGIN,
        );
        b.terminate(
            b_none,
            RTerm::Goto(BlockTarget::new(b_join, vec![none_val])),
        );
        let disc = b.op(b_join, OpKind::Discriminant(phi), U32, NO_ORIGIN);
        b.terminate(
            b_join,
            RTerm::Switch {
                scrut: disc,
                scrut_ty: U32,
                cases: vec![SwitchCase::bare(1, b_some)],
                default: BlockTarget::bare(b_done),
            },
        );
        let r = b.op(
            b_some,
            OpKind::Field {
                base: phi,
                variant: Some(1),
                field: 0,
            },
            ref_u32,
            NO_ORIGIN,
        );
        let v = b.op(b_some, OpKind::Deref(r), U32, NO_ORIGIN);
        b.terminate(b_some, RTerm::Return(Some(v)));
        b.terminate(b_done, RTerm::Return(Some(cond)));
        b.finish()
    };

    f_lookup.verify(&ins.types).unwrap();
    f_caller.verify(&ins.types).unwrap();

    let shared = Arc::new(ins);
    let mk_item = |name: &str, id: ItemId, fn_sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: fn_sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            Arc::clone(&shared),
        );
        it
    };

    let table = BTreeMap::from([
        (
            JsName::from("lookup_opt"),
            mk_item("lookup_opt", id_lookup, f_lookup.sig.clone(), false, &[]),
        ),
        (
            JsName::from("phi_caller"),
            mk_item(
                "phi_caller",
                id_caller,
                f_caller.sig.clone(),
                true,
                &["lookup_opt"],
            ),
        ),
    ]);
    let funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
        (JsName::from("lookup_opt"), Ok(f_lookup)),
        (JsName::from("phi_caller"), Ok(f_caller)),
    ]);
    let speed_opts = Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let plan = AbiPlan::plan_with_effects(AbiPlan::input(
        &table,
        &funcs,
        &speed_opts,
        &BTreeSet::new(),
        InterceptedOpPolicy::baseline(),
    ));

    let sig = plan
        .call_signature(id_lookup)
        .expect("Option<&u32> joined via internal Phi with local None must flatten");
    assert!(
        sig.result
            .as_ref()
            .is_some_and(FlatResult::is_by_value_opt_ref),
        "expected zero-spill ByValueOptRef for Phi-joined Option<&u32>, got {:?}",
        sig.result
    );
    assert_eq!(sig.spill, 0);
}

#[test]
fn excludes_str_call_site_callee_with_ordinary_body_semantic_from_abi_flat() {
    use crate::analysis::reach::InterceptedOpPolicy;
    use crate::item::LinkJir;
    use crate::jir::semantic::{BasicBlock, Body, CallSemantic, FnBody, Terminator};
    use crate::jir::summary::{ItemSummary, PhysicalSummary};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::StandardOperation;
    use mires_object::jir::types::IntWidth;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    let mut ins = interns();
    let u8_ty = TypeId(701);
    let bool_ty = TypeId(702);
    let slice_u8_ty = TypeId(703);
    let ref_slice_u8_ty = TypeId(704);
    ins.types.insert(descriptor(
        u8_ty,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
    ));
    ins.types.insert(descriptor(bool_ty, TypeKind::Bool));
    ins.types.insert(TypeDescriptor {
        id: slice_u8_ty,
        name: None,
        kind: TypeKind::Slice(u8_ty),
        layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(slice_u8_ty),
    });
    let mut ref_slice_desc = descriptor(
        ref_slice_u8_ty,
        TypeKind::Reference {
            pointee: slice_u8_ty,
            mutable: false,
        },
    );
    ref_slice_desc.layout = LayoutFacts::sized(8, NonZeroU64::new(4).unwrap());
    ref_slice_desc.js.shape = JsShape::Pointer(PointerForm::FatSlice);
    ins.types.insert(ref_slice_desc);

    let s_starts_with = ins.intern_str("core$slice$impl_0_starts_with$h0123456789abcdef");
    let id_starts_with = item(980);
    let id_caller = item(981);

    // Callee with `BodySemantic::Ordinary` taking `(&[u8], &[u8]) -> bool` (like `core::slice::starts_with`
    // after safe slice comparison, which backend tags only at call sites via `str_op`).
    let f_starts_with = {
        let mut b = FuncBuilder::new(
            id_starts_with,
            Signature {
                arguments: vec![ref_slice_u8_ty, ref_slice_u8_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let p0 = b.param(ref_slice_u8_ty, OriginId(0));
        let p1 = b.param(ref_slice_u8_ty, OriginId(0));
        let l0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: ins.intern_str("ptr_metadata"),
                types: vec![ref_slice_u8_ty],
                fallback: None,
                args: vec![p0],
                track_caller: CallerLocation::NotTracked,
            },
            U32,
            OriginId(0),
        );
        let l1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: ins.intern_str("ptr_metadata"),
                types: vec![ref_slice_u8_ty],
                fallback: None,
                args: vec![p1],
                track_caller: CallerLocation::NotTracked,
            },
            U32,
            OriginId(0),
        );
        let eq = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: mires_object::jir::semantic::BinaryOp::Eq,
                l: l0,
                r: l1,
                ty: U32,
            },
            bool_ty,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(eq)));
        b.finish()
    };

    let f_caller = {
        let mut b = FuncBuilder::new(
            id_caller,
            Signature {
                arguments: vec![ref_slice_u8_ty, ref_slice_u8_ty],
                result: bool_ty,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let h = b.param(ref_slice_u8_ty, OriginId(0));
        let n = b.param(ref_slice_u8_ty, OriginId(0));
        let res = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_starts_with,
                    link_name: s_starts_with,
                },
                args: vec![h, n],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Standard(StandardOperation::SliceStartsWithU8),
            },
            bool_ty,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
        b.finish()
    };

    f_starts_with.verify(&ins.types).unwrap();
    f_caller.verify(&ins.types).unwrap();

    let shared = Arc::new(ins);
    let mk_item = |name: &str, id: ItemId, fn_sig: Signature, exported: bool, refs: &[&str]| {
        let mut it = link_item(name, refs);
        if exported {
            it.linkage = Linkage::exported(name.into());
        }
        let body = Body::Function(FnBody {
            item: id,
            locals: IndexVec::new(),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: fn_sig,
        });
        let hash = crate::jir::summary::semantic_hash(&body, &shared);
        let physical = PhysicalSummary::of(&body, &shared.types, hash);
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(id))
            .with_hashes(hash, hash)
            .with_deps(refs.iter().map(|r| JsName::from(*r)).collect())
            .with_physical(physical)
            .with_linkage(it.linkage.clone())
            .with_class(ItemClass::AGGREGATE);
        it.jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            Arc::clone(&shared),
        );
        it
    };

    let sw_name = "core$slice$impl_0_starts_with$h0123456789abcdef";
    let table = BTreeMap::from([
        (
            JsName::from(sw_name),
            mk_item(
                sw_name,
                id_starts_with,
                f_starts_with.sig.clone(),
                false,
                &[],
            ),
        ),
        (
            JsName::from("check_prefix"),
            mk_item(
                "check_prefix",
                id_caller,
                f_caller.sig.clone(),
                true,
                &[sw_name],
            ),
        ),
    ]);
    let funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
        (JsName::from(sw_name), Ok(f_starts_with)),
        (JsName::from("check_prefix"), Ok(f_caller)),
    ]);
    let speed_opts = Opts::default()
        .with_optimized()
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed))
        .with_flat_abi(true);
    let plan = AbiPlan::plan_with_effects(AbiPlan::input(
        &table,
        &funcs,
        &speed_opts,
        &BTreeSet::new(),
        InterceptedOpPolicy::baseline(),
    ));

    assert!(
        plan.call_signature(id_starts_with).is_none(),
        "StrCallSite callee (SliceStartsWithU8) with Ordinary BodySemantic must not be flattened by abi_flat"
    );
}
