#![allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-block JIR fixtures inline"
)]

use super::*;
use crate::item::{LinkJir, Linkage};
use crate::jir::interns::Interns;
use crate::jir::origin::CallerLocation;
use crate::jir::repr::{FuncBuilder, PreAbi, VerifiedFunc};
use crate::jir::semantic::{AbiSignature, DefinitionId, Signature, TypeId};
use crate::jir::types::{JsFacts, LayoutFacts, TypeDescriptor, TypeMeta};
use crate::jir::OriginId;
use crate::sourcemap::item_map;

fn run_checked(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
    live: &BTreeSet<JsName>,
    extra_roots: &[String],
) -> PruneInvokeStats {
    let mut verified: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> =
        std::mem::take(funcs)
            .into_iter()
            .map(|(name, res)| {
                let entry = match res {
                    Ok(func) => {
                        let interns = table
                            .get(&name)
                            .and_then(|item| item.jir.interns())
                            .unwrap_or_else(|| panic!("test item `{name}` missing interns"));
                        let carriers = crate::opt::observed_carriers(&func);
                        Ok(func
                            .into_verified_carriers_with_interns::<PreAbi>(interns, carriers)
                            .unwrap_or_else(|err| {
                                panic!("test fixture `{name}` failed verification: {err}")
                            }))
                    }
                    Err(decline) => Err(decline),
                };
                (name, entry)
            })
            .collect();
    let stats = super::run_checked(table, &mut verified, live, extra_roots);
    *funcs = verified
        .into_iter()
        .map(|(name, res)| (name, res.map(VerifiedFunc::into_inner)))
        .collect();
    stats
}

fn run(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
    live: &BTreeSet<JsName>,
) -> usize {
    run_checked(table, funcs, live, &[]).modified
}

const O: OriginId = OriginId(0);
const UNIT: TypeId = TypeId(0);

fn item_id(n: u64) -> ItemId {
    ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: n,
        },
        instantiation: 0,
    }
}

fn test_item(name: &str, interns: Interns) -> LinkItem {
    let mut jir = LinkJir::default();
    jir.use_interns(interns);
    LinkItem {
        name: JsName::new(name.to_owned()),
        kind: ItemKind::Fn,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: name.to_owned(),
        crate_name: "test".to_owned(),
        order: None,
        map: item_map(Vec::new()),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir,
    }
}

fn unit_types(interns: &mut Interns) -> TypeId {
    interns.intern_type(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts {
            sized: true,
            zst: true,
            ..LayoutFacts::default()
        },
        meta: TypeMeta::default(),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: UNIT,
            unsized_tail: None,
            enum_repr: None,
            is_primitive_enum: false,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    UNIT
}

#[test]
fn prunes_non_throwing_direct_invoke_and_sweeps_cleanup() {
    let mut callee_interns = Interns::new();
    let unit = unit_types(&mut callee_interns);
    let callee_sig = Signature {
        arguments: Vec::new(),
        result: unit,
        abi: AbiSignature::default(),
    };
    let mut cb = FuncBuilder::new(item_id(1), callee_sig);
    cb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let callee_func = cb.finish();

    let mut caller_interns = Interns::new();
    let unit_caller = unit_types(&mut caller_interns);
    let target_str = caller_interns.intern_str("non_throwing_callee");
    let caller_sig = Signature {
        arguments: Vec::new(),
        result: unit_caller,
        abi: AbiSignature::default(),
    };
    let mut b = FuncBuilder::new(item_id(2), caller_sig);
    let b0 = FuncBuilder::ENTRY;
    let b_norm = b.block();
    let b_unw = b.block();
    b.invoke_effect(
        b0,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(1),
                link_name: target_str,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
        (b_norm, Vec::new()),
        (b_unw, Vec::new()),
    );
    b.terminate(b_norm, RTerm::Return(None));
    b.terminate(b_unw, RTerm::Throw(None));
    let caller_func = b.finish();

    let mut table = BTreeMap::new();
    table.insert(
        JsName::new("non_throwing_callee".to_owned()),
        test_item("non_throwing_callee", callee_interns),
    );
    table.insert(
        JsName::new("caller".to_owned()),
        test_item("caller", caller_interns),
    );

    let mut funcs = BTreeMap::new();
    funcs.insert(
        JsName::new("non_throwing_callee".to_owned()),
        Ok(callee_func),
    );
    funcs.insert(JsName::new("caller".to_owned()), Ok(caller_func));

    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let modified = run(&table, &mut funcs, &live);
    assert_eq!(modified, 1);

    let updated = funcs
        .get(&JsName::new("caller".to_owned()))
        .unwrap()
        .as_ref()
        .unwrap();
    assert!(!updated.has_invoke(), "non-throwing invoke must be pruned");
    assert!(
        matches!(updated.blocks[RBlockId(0)].term, RTerm::Goto(_, _)),
        "pruned invoke becomes Goto"
    );
}

#[test]
fn preserves_invoke_reaching_throwing_host_op_and_foreign_import() {
    let mut host_callee_interns = Interns::new();
    let unit_h = unit_types(&mut host_callee_interns);
    let section_id = host_callee_interns.intern_str("rcgjs.host.invoke");
    let host_sig = Signature {
        arguments: Vec::new(),
        result: unit_h,
        abi: AbiSignature::default(),
    };
    let mut hb = FuncBuilder::new(item_id(10), host_sig);
    hb.effect(
        FuncBuilder::ENTRY,
        OpKind::Host {
            payload: HostPayload::Marker {
                section: section_id,
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 10,
                },
                helpers: Vec::new(),
            },
            args: Vec::new(),
        },
        O,
    );
    hb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let host_callee = hb.finish();

    let mut caller_interns = Interns::new();
    let unit_c = unit_types(&mut caller_interns);
    let host_target = caller_interns.intern_str("throwing_host_callee");
    let foreign_sym = caller_interns.intern_str("external_c_unwind_fn");
    let caller_sig = Signature {
        arguments: Vec::new(),
        result: unit_c,
        abi: AbiSignature::default(),
    };
    let mut cb = FuncBuilder::new(item_id(11), caller_sig);
    let c0 = FuncBuilder::ENTRY;
    let c_mid = cb.block();
    let c_norm = cb.block();
    let c_unw = cb.block();
    cb.invoke_effect(
        c0,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(10),
                link_name: host_target,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
        (c_mid, Vec::new()),
        (c_unw, Vec::new()),
    );
    cb.invoke_effect(
        c_mid,
        OpKind::Call {
            callee: Callee::Foreign {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 12,
                },
                symbol: foreign_sym,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
        (c_norm, Vec::new()),
        (c_unw, Vec::new()),
    );
    cb.terminate(c_norm, RTerm::Return(None));
    cb.effect(
        c_unw,
        OpKind::Call {
            callee: Callee::Foreign {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 13,
                },
                symbol: foreign_sym,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
    );
    cb.terminate(c_unw, RTerm::Throw(None));
    let caller = cb.finish();

    let mut table = BTreeMap::new();
    table.insert(
        JsName::new("throwing_host_callee".to_owned()),
        test_item("throwing_host_callee", host_callee_interns),
    );
    table.insert(
        JsName::new("caller".to_owned()),
        test_item("caller", caller_interns),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(
        JsName::new("throwing_host_callee".to_owned()),
        Ok(host_callee),
    );
    funcs.insert(JsName::new("caller".to_owned()), Ok(caller));

    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let modified = run(&table, &mut funcs, &live);
    assert_eq!(modified, 0);
    let updated = funcs
        .get(&JsName::new("caller".to_owned()))
        .unwrap()
        .as_ref()
        .unwrap();
    assert!(matches!(
        updated.blocks[RBlockId(0)].term,
        RTerm::Invoke { .. }
    ));
    assert!(matches!(
        updated.blocks[RBlockId(1)].term,
        RTerm::Invoke { .. }
    ));
}

#[test]
fn prunes_two_hop_invoke_chain_with_throw_none_cleanup_pads() {
    let mut leaf_interns = Interns::new();
    let unit_leaf = unit_types(&mut leaf_interns);
    let mut lb = FuncBuilder::new(
        item_id(10),
        Signature {
            arguments: Vec::new(),
            result: unit_leaf,
            abi: AbiSignature::default(),
        },
    );
    lb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let leaf = lb.finish();

    let mut inner_interns = Interns::new();
    let unit_inner = unit_types(&mut inner_interns);
    let leaf_sym = inner_interns.intern_str("leaf");
    let mut ib = FuncBuilder::new(
        item_id(11),
        Signature {
            arguments: Vec::new(),
            result: unit_inner,
            abi: AbiSignature::default(),
        },
    );
    let i0 = FuncBuilder::ENTRY;
    let i_norm = ib.block();
    let i_unw = ib.block();
    ib.invoke_effect(
        i0,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(10),
                link_name: leaf_sym,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
        (i_norm, Vec::new()),
        (i_unw, Vec::new()),
    );
    ib.terminate(i_norm, RTerm::Return(None));
    ib.terminate(i_unw, RTerm::Throw(None));
    let inner = ib.finish();

    let mut outer_interns = Interns::new();
    let unit_outer = unit_types(&mut outer_interns);
    let inner_sym = outer_interns.intern_str("inner");
    let mut ob = FuncBuilder::new(
        item_id(12),
        Signature {
            arguments: Vec::new(),
            result: unit_outer,
            abi: AbiSignature::default(),
        },
    );
    let o0 = FuncBuilder::ENTRY;
    let o_norm = ob.block();
    let o_unw = ob.block();
    ob.invoke_effect(
        o0,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(11),
                link_name: inner_sym,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
        (o_norm, Vec::new()),
        (o_unw, Vec::new()),
    );
    ob.terminate(o_norm, RTerm::Return(None));
    ob.terminate(o_unw, RTerm::Throw(None));
    let outer = ob.finish();

    let mut table = BTreeMap::new();
    table.insert(
        JsName::new("leaf".to_owned()),
        test_item("leaf", leaf_interns),
    );
    table.insert(
        JsName::new("inner".to_owned()),
        test_item("inner", inner_interns),
    );
    table.insert(
        JsName::new("outer".to_owned()),
        test_item("outer", outer_interns),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::new("leaf".to_owned()), Ok(leaf));
    funcs.insert(JsName::new("inner".to_owned()), Ok(inner));
    funcs.insert(JsName::new("outer".to_owned()), Ok(outer));

    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let modified = run(&table, &mut funcs, &live);
    assert_eq!(modified, 2, "both inner and outer Invokes must be pruned");
    assert!(!funcs[&JsName::new("inner".to_owned())]
        .as_ref()
        .unwrap()
        .has_invoke());
    assert!(!funcs[&JsName::new("outer".to_owned())]
        .as_ref()
        .unwrap()
        .has_invoke());
}

#[test]
fn preserves_standard_op_invoke_when_direct_callee_throws() {
    use crate::jir::semantic::StandardOperation;

    let mut fmt_interns = Interns::new();
    let unit_fmt = unit_types(&mut fmt_interns);
    let section_id = fmt_interns.intern_str("rcgjs.host.invoke");
    let mut fb = FuncBuilder::new(
        item_id(20),
        Signature {
            arguments: Vec::new(),
            result: unit_fmt,
            abi: AbiSignature::default(),
        },
    );
    fb.effect(
        FuncBuilder::ENTRY,
        OpKind::Host {
            payload: HostPayload::Marker {
                section: section_id,
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 20,
                },
                helpers: Vec::new(),
            },
            args: Vec::new(),
        },
        O,
    );
    fb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let throwing_fmt = fb.finish();

    let mut caller_interns = Interns::new();
    let unit_caller = unit_types(&mut caller_interns);
    let fmt_sym = caller_interns.intern_str("fmt_to_string_throwing");
    let cleanup_sym = caller_interns.intern_str("cleanup_pad");
    let mut cb = FuncBuilder::new(
        item_id(21),
        Signature {
            arguments: Vec::new(),
            result: unit_caller,
            abi: AbiSignature::default(),
        },
    );
    let b0 = FuncBuilder::ENTRY;
    let b_norm = cb.block();
    let b_unw = cb.block();
    cb.invoke_effect(
        b0,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(20),
                link_name: fmt_sym,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::FormatArgsToString),
            host: None,
        },
        O,
        (b_norm, Vec::new()),
        (b_unw, Vec::new()),
    );
    cb.terminate(b_norm, RTerm::Return(None));
    cb.effect(
        b_unw,
        OpKind::Call {
            callee: Callee::Foreign {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 22,
                },
                symbol: cleanup_sym,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
    );
    cb.terminate(b_unw, RTerm::Throw(None));
    let caller = cb.finish();

    let mut table = BTreeMap::new();
    table.insert(
        JsName::new("fmt_to_string_throwing".to_owned()),
        test_item("fmt_to_string_throwing", fmt_interns),
    );
    table.insert(
        JsName::new("caller".to_owned()),
        test_item("caller", caller_interns),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(
        JsName::new("fmt_to_string_throwing".to_owned()),
        Ok(throwing_fmt),
    );
    funcs.insert(JsName::new("caller".to_owned()), Ok(caller));

    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let modified = run(&table, &mut funcs, &live);
    assert_eq!(
        modified, 0,
        "Standard op with throwing Callee::Direct body must not be pruned"
    );
    assert!(funcs[&JsName::new("caller".to_owned())]
        .as_ref()
        .unwrap()
        .has_invoke());
}

#[test]
fn prunes_v0_mangled_alloc_shim_and_passthrough_rethrow_invoke() {
    let mut leaf_interns = Interns::new();
    let unit_leaf = unit_types(&mut leaf_interns);
    let rust_alloc_sym = leaf_interns.intern_str("_RNvCsxyz_7___rustc12___rust_alloc");
    let rt_sym = leaf_interns.intern_str("str_len");
    let mut lb = FuncBuilder::new(
        item_id(30),
        Signature {
            arguments: Vec::new(),
            result: unit_leaf,
            abi: AbiSignature::default(),
        },
    );
    lb.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: Callee::Foreign {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 31,
                },
                symbol: rust_alloc_sym,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
    );
    lb.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: Callee::Runtime {
                member: rt_sym,
                sysroot: true,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
    );
    lb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let non_throwing_alloc_fn = lb.finish();

    // Throwing callee that guarantees an unwind edge cannot be dropped by calleepurity alone,
    // yet a caller Invoke targeting a pure pass-through `Throw(None)` unwind block IS pruned.
    let mut throw_interns = Interns::new();
    let unit_throw = unit_types(&mut throw_interns);
    let section_id = throw_interns.intern_str("rcgjs.host.invoke");
    let mut tb = FuncBuilder::new(
        item_id(32),
        Signature {
            arguments: Vec::new(),
            result: unit_throw,
            abi: AbiSignature::default(),
        },
    );
    tb.effect(
        FuncBuilder::ENTRY,
        OpKind::Host {
            payload: HostPayload::Marker {
                section: section_id,
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 32,
                },
                helpers: Vec::new(),
            },
            args: Vec::new(),
        },
        O,
    );
    tb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let throwing_callee = tb.finish();

    let mut caller_interns = Interns::new();
    let unit_c = unit_types(&mut caller_interns);
    let alloc_fn_sym = caller_interns.intern_str("non_throwing_alloc_fn");
    let throw_fn_sym = caller_interns.intern_str("throwing_callee");
    let mut cb = FuncBuilder::new(
        item_id(33),
        Signature {
            arguments: Vec::new(),
            result: unit_c,
            abi: AbiSignature::default(),
        },
    );
    let b0 = FuncBuilder::ENTRY;
    let b_mid = cb.block();
    let b_norm = cb.block();
    let b_unw = cb.block();
    cb.invoke_effect(
        b0,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(30),
                link_name: alloc_fn_sym,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
        (b_mid, Vec::new()),
        (b_unw, Vec::new()),
    );
    cb.invoke_effect(
        b_mid,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(32),
                link_name: throw_fn_sym,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
        (b_norm, Vec::new()),
        (b_unw, Vec::new()),
    );
    cb.terminate(b_norm, RTerm::Return(None));
    cb.terminate(b_unw, RTerm::Throw(None));
    let caller = cb.finish();

    let mut alloc_shim_item = test_item("_RNvCsxyz_7___rustc12___rust_alloc", Interns::new());
    alloc_shim_item.kind = ItemKind::Alloc;
    let mut table = BTreeMap::new();
    table.insert(
        JsName::new("_RNvCsxyz_7___rustc12___rust_alloc".to_owned()),
        alloc_shim_item,
    );
    table.insert(
        JsName::new("non_throwing_alloc_fn".to_owned()),
        test_item("non_throwing_alloc_fn", leaf_interns),
    );
    table.insert(
        JsName::new("throwing_callee".to_owned()),
        test_item("throwing_callee", throw_interns),
    );
    table.insert(
        JsName::new("caller".to_owned()),
        test_item("caller", caller_interns),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(
        JsName::new("non_throwing_alloc_fn".to_owned()),
        Ok(non_throwing_alloc_fn),
    );
    funcs.insert(
        JsName::new("throwing_callee".to_owned()),
        Ok(throwing_callee),
    );
    funcs.insert(JsName::new("caller".to_owned()), Ok(caller));

    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let modified = run(&table, &mut funcs, &live);
    assert_eq!(modified, 1);
    assert!(
        !funcs[&JsName::new("caller".to_owned())]
            .as_ref()
            .unwrap()
            .has_invoke(),
        "both non-throwing alloc shim invoke and pass-through rethrow invoke must prune"
    );
}

#[test]
fn preserves_invoke_to_throwing_custom_global_allocator_and_rust_prefixed_import() {
    let mut alloc_interns = Interns::new();
    let unit_alloc = unit_types(&mut alloc_interns);
    let section_id = alloc_interns.intern_str("rcgjs.host.invoke");
    let mut ab = FuncBuilder::new(
        item_id(40),
        Signature {
            arguments: Vec::new(),
            result: unit_alloc,
            abi: AbiSignature::default(),
        },
    );
    ab.effect(
        FuncBuilder::ENTRY,
        OpKind::Host {
            payload: HostPayload::Marker {
                section: section_id,
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 40,
                },
                helpers: Vec::new(),
            },
            args: Vec::new(),
        },
        O,
    );
    ab.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let throwing_alloc = ab.finish();

    let alloc_name = "_RNvCsabc_7___rustc12___rust_alloc";
    let mut caller_interns = Interns::new();
    let unit_caller = unit_types(&mut caller_interns);
    let alloc_sym = caller_interns.intern_str(alloc_name);
    let import_sym = caller_interns.intern_str("___rust_foo_import");
    let mut cb = FuncBuilder::new(
        item_id(41),
        Signature {
            arguments: Vec::new(),
            result: unit_caller,
            abi: AbiSignature::default(),
        },
    );
    let b0 = FuncBuilder::ENTRY;
    let b_mid = cb.block();
    let b_norm = cb.block();
    let b_unw = cb.block();
    cb.invoke_effect(
        b0,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(40),
                link_name: alloc_sym,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
        (b_mid, Vec::new()),
        (b_unw, Vec::new()),
    );
    cb.invoke_effect(
        b_mid,
        OpKind::Call {
            callee: Callee::Foreign {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: 42,
                },
                symbol: import_sym,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
        (b_norm, Vec::new()),
        (b_unw, Vec::new()),
    );
    cb.terminate(b_norm, RTerm::Return(None));
    cb.effect(
        b_unw,
        OpKind::Host {
            payload: HostPayload::Marker {
                section: caller_interns.intern_str("rcgjs.host.isnull"),
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 43,
                },
                helpers: Vec::new(),
            },
            args: Vec::new(),
        },
        O,
    );
    cb.terminate(b_unw, RTerm::Throw(None));
    let caller = cb.finish();

    let mut alloc_item = test_item(alloc_name, alloc_interns);
    alloc_item.allocator_provider = AllocatorProvider::Custom;
    let mut import_item = test_item("___rust_foo_import", Interns::new());
    import_item.kind = ItemKind::Import;

    let mut table = BTreeMap::new();
    table.insert(JsName::new(alloc_name.to_owned()), alloc_item);
    table.insert(JsName::new("___rust_foo_import".to_owned()), import_item);
    table.insert(
        JsName::new("caller".to_owned()),
        test_item("caller", caller_interns),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::new(alloc_name.to_owned()), Ok(throwing_alloc));
    funcs.insert(JsName::new("caller".to_owned()), Ok(caller));

    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let modified = run(&table, &mut funcs, &live);
    assert_eq!(
        modified, 0,
        "throwing custom global allocator and ___rust_* import must not be pruned"
    );
    let updated = funcs[&JsName::new("caller".to_owned())].as_ref().unwrap();
    assert!(matches!(
        updated.blocks[RBlockId(0)].term,
        RTerm::Invoke { .. }
    ));
    assert!(matches!(
        updated.blocks[RBlockId(1)].term,
        RTerm::Invoke { .. }
    ));
}

#[test]
fn prunes_invoke_with_noop_unwind_chain_and_preserves_exceeding_hop_limit() {
    use crate::jir::repr::Root;
    use crate::jir::semantic::ConstTree;

    let sig = |result| Signature {
        arguments: Vec::new(),
        result,
        abi: AbiSignature::default(),
    };
    let mut noop_b = FuncBuilder::new(item_id(10), sig(UNIT));
    noop_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let noop_fn = noop_b.finish();

    let mut non_noop_interns = Interns::new();
    let unit_non_noop = unit_types(&mut non_noop_interns);
    let host_sec = non_noop_interns.intern_str("rcgjs.host.isnull");
    let mut non_noop_b = FuncBuilder::new(item_id(11), sig(unit_non_noop));
    non_noop_b.effect(
        FuncBuilder::ENTRY,
        OpKind::Host {
            payload: HostPayload::Marker {
                section: host_sec,
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 11,
                },
                helpers: Vec::new(),
            },
            args: Vec::new(),
        },
        O,
    );
    non_noop_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let non_noop_fn = non_noop_b.finish();

    // Caller has three throwing Invokes:
    // 1) unwinds through a 4-block chain (Copy/Move + DropGlue::None + Direct noop drop +
    //    Direct noop call -> Throw(None)) => PRUNED;
    // 2) unwinds through a 65-block Goto chain (> 64-block DAG cap) => PRESERVED;
    // 3) unwinds through a block calling `non_noop_fn` => PRESERVED.
    let mut interns = Interns::new();
    interns.intern_type(TypeDescriptor {
        id: UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts {
            size: Some(0),
            zst: true,
            sized: true,
            ..LayoutFacts::default()
        },
        meta: TypeMeta::default(),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: UNIT,
            unsized_tail: None,
            enum_repr: None,
            is_primitive_enum: false,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    let noop_str = interns.intern_str("noop_drop");
    let non_noop_str = interns.intern_str("side_effect");
    let throwing_host = HostPayload::Marker {
        section: interns.intern_str("rcgjs.host.invoke"),
        def: DefinitionId {
            crate_id: 0,
            local_hash: 50,
        },
        helpers: Vec::new(),
    };

    let mut cb = FuncBuilder::new(item_id(1), sig(UNIT));
    let unit_cell = cb.cell(UNIT, false, O);
    cb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(unit_cell), O);
    let unit_val = cb.op(FuncBuilder::ENTRY, OpKind::Const(ConstTree::Unit), UNIT, O);
    cb.effect(
        FuncBuilder::ENTRY,
        OpKind::CellStore {
            cell: unit_cell,
            v: unit_val,
        },
        O,
    );
    let b1 = cb.block();
    let b2 = cb.block();
    let b_done = cb.block();

    // Invoke #1 (entry): unwinds via 4 noop blocks -> Throw(None) => pruned.
    let u1_a = cb.block();
    let u1_b = cb.block();
    let u1_c = cb.block();
    let u1_d = cb.block();
    cb.invoke_effect(
        FuncBuilder::ENTRY,
        OpKind::Host {
            payload: throwing_host.clone(),
            args: Vec::new(),
        },
        O,
        (b1, Vec::new()),
        (u1_a, Vec::new()),
    );
    let copied = cb.op(u1_a, OpKind::Copy(unit_val), UNIT, O);
    let _moved = cb.op(u1_a, OpKind::Move(copied), UNIT, O);
    cb.effect(
        u1_a,
        OpKind::Drop {
            root: Root::Cell(unit_cell),
            path: Vec::new(),
            glue: DropGlue::None,
        },
        O,
    );
    cb.terminate(u1_a, RTerm::Goto(u1_b, Vec::new()));
    cb.effect(
        u1_b,
        OpKind::Drop {
            root: Root::Cell(unit_cell),
            path: Vec::new(),
            glue: DropGlue::Direct {
                item: item_id(10),
                link_name: noop_str,
            },
        },
        O,
    );
    cb.terminate(u1_b, RTerm::Goto(u1_c, Vec::new()));
    let _unused_res = cb.op(
        u1_c,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(10),
                link_name: noop_str,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        UNIT,
        O,
    );
    cb.effect(
        u1_c,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(10),
                link_name: noop_str,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
    );
    cb.terminate(u1_c, RTerm::Goto(u1_d, Vec::new()));
    cb.terminate(u1_d, RTerm::Throw(None));

    // Invoke #2 (b1): unwinds via 65 blocks (> 64-block cap) -> Throw(None) => preserved.
    let mut long_chain = Vec::with_capacity(65);
    for _ in 0..65 {
        long_chain.push(cb.block());
    }
    cb.invoke_effect(
        b1,
        OpKind::Host {
            payload: throwing_host.clone(),
            args: Vec::new(),
        },
        O,
        (b2, Vec::new()),
        (long_chain[0], Vec::new()),
    );
    for w in long_chain.windows(2) {
        cb.terminate(w[0], RTerm::Goto(w[1], Vec::new()));
    }
    cb.terminate(long_chain[64], RTerm::Throw(None));

    // Invoke #3 (b2): unwinds via a block calling `non_noop_fn` => preserved.
    let u3 = cb.block();
    cb.invoke_effect(
        b2,
        OpKind::Host {
            payload: throwing_host,
            args: Vec::new(),
        },
        O,
        (b_done, Vec::new()),
        (u3, Vec::new()),
    );
    cb.effect(
        u3,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(11),
                link_name: non_noop_str,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
    );
    cb.terminate(u3, RTerm::Throw(None));
    cb.terminate(b_done, RTerm::Return(None));

    let caller = cb.finish();
    let mut table = BTreeMap::new();
    table.insert(JsName::new("noop_drop".to_owned()), {
        let mut noop_interns = Interns::new();
        unit_types(&mut noop_interns);
        test_item("noop_drop", noop_interns)
    });
    table.insert(
        JsName::new("side_effect".to_owned()),
        test_item("side_effect", non_noop_interns),
    );
    table.insert(
        JsName::new("caller".to_owned()),
        test_item("caller", interns),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::new("noop_drop".to_owned()), Ok(noop_fn));
    funcs.insert(JsName::new("side_effect".to_owned()), Ok(non_noop_fn));
    funcs.insert(JsName::new("caller".to_owned()), Ok(caller));

    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let modified = run(&table, &mut funcs, &live);
    assert_eq!(modified, 1);
    let updated = funcs[&JsName::new("caller".to_owned())].as_ref().unwrap();
    assert!(matches!(updated.blocks[RBlockId(0)].term, RTerm::Goto(..)));
    assert!(matches!(
        updated.blocks[RBlockId(1)].term,
        RTerm::Invoke { .. }
    ));
    assert!(matches!(
        updated.blocks[RBlockId(2)].term,
        RTerm::Invoke { .. }
    ));
}

fn build_caller_with_cleanup_drop(
    caller_interns: &mut Interns,
    unit: TypeId,
    callee: Callee,
    drop_name: &str,
) -> Func {
    use crate::jir::repr::Root;

    let drop_str = caller_interns.intern_str(drop_name);
    let mut cb = FuncBuilder::new(
        item_id(101),
        Signature {
            arguments: Vec::new(),
            result: unit,
            abi: AbiSignature::default(),
        },
    );
    let drop_cell = cb.cell(unit, false, O);
    cb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(drop_cell), O);
    let b0 = FuncBuilder::ENTRY;
    let b_norm = cb.block();
    let b_unw = cb.block();
    cb.invoke_effect(
        b0,
        OpKind::Call {
            callee,
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
        (b_norm, Vec::new()),
        (b_unw, Vec::new()),
    );
    cb.terminate(b_norm, RTerm::Return(None));
    cb.effect(
        b_unw,
        OpKind::Drop {
            root: Root::Cell(drop_cell),
            path: Vec::new(),
            glue: DropGlue::Direct {
                item: item_id(102),
                link_name: drop_str,
            },
        },
        O,
    );
    cb.terminate(b_unw, RTerm::Throw(None));
    cb.finish()
}

fn build_non_empty_drop(drop_interns: &mut Interns, unit: TypeId) -> Func {
    let host_throw = drop_interns.intern_str("host_note");
    let mut db = FuncBuilder::new(
        item_id(102),
        Signature {
            arguments: Vec::new(),
            result: unit,
            abi: AbiSignature::default(),
        },
    );
    db.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: Callee::Runtime {
                member: host_throw,
                sysroot: false,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
    );
    db.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    db.finish()
}

#[test]
fn preserves_invoke_calling_user_rust_begin_unwind_and_drop() {
    let mut unwind_interns = Interns::new();
    let unit_u = unit_types(&mut unwind_interns);
    let host_throw = unwind_interns.intern_str("host_throw");
    let mut ub = FuncBuilder::new(
        item_id(100),
        Signature {
            arguments: Vec::new(),
            result: unit_u,
            abi: AbiSignature::default(),
        },
    );
    ub.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: Callee::Runtime {
                member: host_throw,
                sysroot: false,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
    );
    ub.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let user_unwind = ub.finish();

    let mut drop_interns = Interns::new();
    let unit_d = unit_types(&mut drop_interns);
    let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

    let mut caller_interns = Interns::new();
    let unit_c = unit_types(&mut caller_interns);
    let unwind_str = caller_interns.intern_str("user_rust_begin_unwind");
    let caller = build_caller_with_cleanup_drop(
        &mut caller_interns,
        unit_c,
        Callee::Direct {
            item: item_id(100),
            link_name: unwind_str,
        },
        "real_drop",
    );

    let mut table = BTreeMap::new();
    table.insert(
        JsName::new("user_rust_begin_unwind".to_owned()),
        test_item("user_rust_begin_unwind", unwind_interns),
    );
    table.insert(
        JsName::new("real_drop".to_owned()),
        test_item("real_drop", drop_interns),
    );
    table.insert(
        JsName::new("caller".to_owned()),
        test_item("caller", caller_interns),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(
        JsName::new("user_rust_begin_unwind".to_owned()),
        Ok(user_unwind),
    );
    funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
    funcs.insert(JsName::new("caller".to_owned()), Ok(caller));

    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let stats = run_checked(&table, &mut funcs, &live, &[]);
    assert_eq!(stats.modified, 0);
    assert!(funcs[&JsName::new("caller".to_owned())]
        .as_ref()
        .unwrap()
        .has_invoke());
}

#[test]
fn preserves_non_sysroot_runtime_imports_and_unresolved_foreign() {
    for sym in ["clone", "copy", "alloc", "custom_rust_begin_unwind"] {
        let mut drop_interns = Interns::new();
        let unit_d = unit_types(&mut drop_interns);
        let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

        let mut caller_interns = Interns::new();
        let unit_c = unit_types(&mut caller_interns);
        let sym_id = caller_interns.intern_str(sym);
        let caller = build_caller_with_cleanup_drop(
            &mut caller_interns,
            unit_c,
            Callee::Runtime {
                member: sym_id,
                sysroot: false,
            },
            "real_drop",
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("real_drop".to_owned()),
            test_item("real_drop", drop_interns),
        );
        table.insert(
            JsName::new("caller".to_owned()),
            test_item("caller", caller_interns),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
        funcs.insert(JsName::new("caller".to_owned()), Ok(caller));

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let stats = run_checked(&table, &mut funcs, &live, &[]);
        assert_eq!(
            stats.modified, 0,
            "non-sysroot Callee::Runtime `{sym}` must not be pruned"
        );
        assert!(funcs[&JsName::new("caller".to_owned())]
            .as_ref()
            .unwrap()
            .has_invoke());
    }

    // Unresolved Callee::Foreign not in `table` must also not be pruned even if named `clone`.
    let mut drop_interns = Interns::new();
    let unit_d = unit_types(&mut drop_interns);
    let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

    let mut caller_interns = Interns::new();
    let unit_c = unit_types(&mut caller_interns);
    let foreign_sym = caller_interns.intern_str("clone");
    let caller = build_caller_with_cleanup_drop(
        &mut caller_interns,
        unit_c,
        Callee::Foreign {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 109,
            },
            symbol: foreign_sym,
        },
        "real_drop",
    );

    let mut table = BTreeMap::new();
    table.insert(
        JsName::new("real_drop".to_owned()),
        test_item("real_drop", drop_interns),
    );
    table.insert(
        JsName::new("caller".to_owned()),
        test_item("caller", caller_interns),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
    funcs.insert(JsName::new("caller".to_owned()), Ok(caller));

    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let stats = run_checked(&table, &mut funcs, &live, &[]);
    assert_eq!(stats.modified, 0);
    assert!(funcs[&JsName::new("caller".to_owned())]
        .as_ref()
        .unwrap()
        .has_invoke());
}

#[test]
fn preserves_spoofed_core_crate_fn_calling_throwing_host() {
    let mut spoof_interns = Interns::new();
    let unit_s = unit_types(&mut spoof_interns);
    let host_throw = spoof_interns.intern_str("host_throw");
    let mut sb = FuncBuilder::new(
        item_id(110),
        Signature {
            arguments: Vec::new(),
            result: unit_s,
            abi: AbiSignature::default(),
        },
    );
    sb.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: Callee::Runtime {
                member: host_throw,
                sysroot: false,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
    );
    sb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let spoof_fn = sb.finish();

    let mut spoof_item = test_item("core::panicking::panic_spoof", spoof_interns);
    spoof_item.crate_name = "core".to_owned();
    spoof_item.debug_path = "core::panicking::panic".to_owned();

    let mut drop_interns = Interns::new();
    let unit_d = unit_types(&mut drop_interns);
    let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

    let mut caller_interns = Interns::new();
    let unit_c = unit_types(&mut caller_interns);
    let spoof_str = caller_interns.intern_str("core::panicking::panic_spoof");
    let caller = build_caller_with_cleanup_drop(
        &mut caller_interns,
        unit_c,
        Callee::Direct {
            item: item_id(110),
            link_name: spoof_str,
        },
        "real_drop",
    );

    let mut table = BTreeMap::new();
    table.insert(
        JsName::new("core::panicking::panic_spoof".to_owned()),
        spoof_item,
    );
    table.insert(
        JsName::new("real_drop".to_owned()),
        test_item("real_drop", drop_interns),
    );
    table.insert(
        JsName::new("caller".to_owned()),
        test_item("caller", caller_interns),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(
        JsName::new("core::panicking::panic_spoof".to_owned()),
        Ok(spoof_fn),
    );
    funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
    funcs.insert(JsName::new("caller".to_owned()), Ok(caller));

    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let stats = run_checked(&table, &mut funcs, &live, &[]);
    assert_eq!(stats.modified, 0);
    assert!(funcs[&JsName::new("caller".to_owned())]
        .as_ref()
        .unwrap()
        .has_invoke());
}

#[test]
fn negative_witness_rejects_false_claims_and_fault_injection_rolls_back() {
    // 1) False ProtectedOpCannotThrow: callee calls `user_rust_begin_unwind` (throwing).
    {
        let mut unwind_interns = Interns::new();
        let unit_u = unit_types(&mut unwind_interns);
        let host_throw = unwind_interns.intern_str("host_throw");
        let mut ub = FuncBuilder::new(
            item_id(120),
            Signature {
                arguments: Vec::new(),
                result: unit_u,
                abi: AbiSignature::default(),
            },
        );
        ub.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: Callee::Runtime {
                    member: host_throw,
                    sysroot: false,
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
            O,
        );
        ub.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let user_unwind = ub.finish();

        let mut drop_interns = Interns::new();
        let unit_d = unit_types(&mut drop_interns);
        let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

        let mut caller_interns = Interns::new();
        let unit_c = unit_types(&mut caller_interns);
        let unwind_str = caller_interns.intern_str("user_rust_begin_unwind");
        let caller = build_caller_with_cleanup_drop(
            &mut caller_interns,
            unit_c,
            Callee::Direct {
                item: item_id(120),
                link_name: unwind_str,
            },
            "real_drop",
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("user_rust_begin_unwind".to_owned()),
            test_item("user_rust_begin_unwind", unwind_interns),
        );
        table.insert(
            JsName::new("real_drop".to_owned()),
            test_item("real_drop", drop_interns),
        );
        let caller_item = test_item("caller", caller_interns);
        let caller_interns_ref = caller_item.jir.interns().unwrap().clone();
        table.insert(JsName::new("caller".to_owned()), caller_item);

        let mut funcs = BTreeMap::new();
        funcs.insert(
            JsName::new("user_rust_begin_unwind".to_owned()),
            Ok(user_unwind),
        );
        funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
        funcs.insert(JsName::new("caller".to_owned()), Ok(caller.clone()));

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let false_protected = [InvokePrunedSite {
            block: FuncBuilder::ENTRY,
            reason: InvokePruneReason::ProtectedOpCannotThrow,
        }];
        assert!(
            witness::check_invoke_pruning(
                &caller,
                &caller_interns_ref,
                &false_protected,
                &table,
                &funcs,
                &live,
                &[],
            )
            .is_err(),
            "false ProtectedOpCannotThrow for user_rust_begin_unwind must fail"
        );

        let false_noop = [InvokePrunedSite {
            block: FuncBuilder::ENTRY,
            reason: InvokePruneReason::NoopUnwindChain,
        }];
        assert!(
            witness::check_invoke_pruning(
                &caller,
                &caller_interns_ref,
                &false_noop,
                &table,
                &funcs,
                &live,
                &[],
            )
            .is_err(),
            "false NoopUnwindChain with real DropGlue::Direct must fail"
        );
    }

    // 2) False ProtectedOpCannotThrow: direct non-sysroot `Callee::Runtime { member: "clone", sysroot: false }`.
    {
        let mut drop_interns = Interns::new();
        let unit_d = unit_types(&mut drop_interns);
        let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

        let mut caller_interns = Interns::new();
        let unit_c = unit_types(&mut caller_interns);
        let clone_str = caller_interns.intern_str("clone");
        let caller = build_caller_with_cleanup_drop(
            &mut caller_interns,
            unit_c,
            Callee::Runtime {
                member: clone_str,
                sysroot: false,
            },
            "real_drop",
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("real_drop".to_owned()),
            test_item("real_drop", drop_interns),
        );
        let caller_item = test_item("caller", caller_interns);
        let caller_interns_ref = caller_item.jir.interns().unwrap().clone();
        table.insert(JsName::new("caller".to_owned()), caller_item);

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
        funcs.insert(JsName::new("caller".to_owned()), Ok(caller.clone()));

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let false_protected = [InvokePrunedSite {
            block: FuncBuilder::ENTRY,
            reason: InvokePruneReason::ProtectedOpCannotThrow,
        }];
        assert!(
            witness::check_invoke_pruning(
                &caller,
                &caller_interns_ref,
                &false_protected,
                &table,
                &funcs,
                &live,
                &[],
            )
            .is_err(),
            "false ProtectedOpCannotThrow for non-sysroot clone must fail"
        );
    }

    // 3) `RCGJS_WITNESS_FAULT=prune-invoke` rolls back all Invokes and increments `witnesses_failed`.
    {
        let mut callee_interns = Interns::new();
        let unit_callee = unit_types(&mut callee_interns);
        let mut cb = FuncBuilder::new(
            item_id(130),
            Signature {
                arguments: Vec::new(),
                result: unit_callee,
                abi: AbiSignature::default(),
            },
        );
        cb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let callee_func = cb.finish();

        let mut caller_interns = Interns::new();
        let unit_caller = unit_types(&mut caller_interns);
        let target_str = caller_interns.intern_str("non_throwing_callee");
        let mut b = FuncBuilder::new(
            item_id(131),
            Signature {
                arguments: Vec::new(),
                result: unit_caller,
                abi: AbiSignature::default(),
            },
        );
        let b0 = FuncBuilder::ENTRY;
        let b_norm = b.block();
        let b_unw = b.block();
        b.invoke_effect(
            b0,
            OpKind::Call {
                callee: Callee::Direct {
                    item: item_id(130),
                    link_name: target_str,
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
            O,
            (b_norm, Vec::new()),
            (b_unw, Vec::new()),
        );
        b.terminate(b_norm, RTerm::Return(None));
        b.terminate(b_unw, RTerm::Throw(None));
        let caller_func = b.finish();

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("non_throwing_callee".to_owned()),
            test_item("non_throwing_callee", callee_interns),
        );
        table.insert(
            JsName::new("caller".to_owned()),
            test_item("caller", caller_interns),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(
            JsName::new("non_throwing_callee".to_owned()),
            Ok(callee_func),
        );
        funcs.insert(JsName::new("caller".to_owned()), Ok(caller_func));
        let live: BTreeSet<JsName> = table.keys().cloned().collect();

        let _fault = witness::ScopedWitnessFault::new("prune-invoke");
        let stats = run_checked(&table, &mut funcs, &live, &[]);
        assert_eq!(stats.modified, 0, "fault injection must roll back");
        assert!(stats.witnesses_failed > 0);
        assert_eq!(stats.witnesses_recorded, 0);
        assert!(
            funcs[&JsName::new("caller".to_owned())]
                .as_ref()
                .unwrap()
                .has_invoke(),
            "rolled-back caller must preserve its RTerm::Invoke"
        );
    }
}

#[test]
fn preserves_raw_parts_semantic_when_callee_throws_and_witness_rejects() {
    use crate::jir::repr::Root;

    let mut drop_interns = Interns::new();
    let unit_d = unit_types(&mut drop_interns);
    let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

    let mut caller_interns = Interns::new();
    let unit_c = unit_types(&mut caller_interns);
    let copy_sym = caller_interns.intern_str("copy");
    let drop_str = caller_interns.intern_str("real_drop");
    let mut cb = FuncBuilder::new(
        item_id(140),
        Signature {
            arguments: Vec::new(),
            result: unit_c,
            abi: AbiSignature::default(),
        },
    );
    let drop_cell = cb.cell(unit_c, false, O);
    cb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(drop_cell), O);
    let b0 = FuncBuilder::ENTRY;
    let b_norm = cb.block();
    let b_unw = cb.block();
    cb.invoke_effect(
        b0,
        OpKind::Call {
            callee: Callee::Runtime {
                member: copy_sym,
                sysroot: false,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::RawParts,
            host: None,
        },
        O,
        (b_norm, Vec::new()),
        (b_unw, Vec::new()),
    );
    cb.terminate(b_norm, RTerm::Return(None));
    cb.effect(
        b_unw,
        OpKind::Drop {
            root: Root::Cell(drop_cell),
            path: Vec::new(),
            glue: DropGlue::Direct {
                item: item_id(102),
                link_name: drop_str,
            },
        },
        O,
    );
    cb.terminate(b_unw, RTerm::Throw(None));
    let caller = cb.finish();

    let mut table = BTreeMap::new();
    table.insert(
        JsName::new("real_drop".to_owned()),
        test_item("real_drop", drop_interns),
    );
    let caller_item = test_item("caller", caller_interns);
    let caller_interns_ref = caller_item.jir.interns().unwrap().clone();
    table.insert(JsName::new("caller".to_owned()), caller_item);

    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
    funcs.insert(JsName::new("caller".to_owned()), Ok(caller.clone()));

    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let stats = run_checked(&table, &mut funcs, &live, &[]);
    assert_eq!(stats.modified, 0, "RawParts must not bypass callee check");
    assert!(funcs[&JsName::new("caller".to_owned())]
        .as_ref()
        .unwrap()
        .has_invoke());
    assert!(
        witness::check_invoke_pruning(
            &caller,
            &caller_interns_ref,
            &[InvokePrunedSite {
                block: FuncBuilder::ENTRY,
                reason: InvokePruneReason::ProtectedOpCannotThrow,
            }],
            &table,
            &funcs,
            &live,
            &[],
        )
        .is_err(),
        "witness must reject RawParts with non-sysroot callee"
    );
}

#[test]
fn preserves_indirect_call_with_const_global_fn_or_external_fn_ptr_and_witness_rejects() {
    use crate::jir::interns::SigId;
    use crate::jir::semantic::{CastKind, ConstTree, DirectItemRef, GlobalReference};

    fn intern_fn_types(interns: &mut Interns) -> (TypeId, TypeId, TypeId, TypeId) {
        let unit = unit_types(interns);
        let fn_ptr = TypeId(1);
        let pure_fndef = TypeId(2);
        let throw_fndef = TypeId(3);
        let pure_str = interns.intern_str("pure_fn");
        let throw_str = interns.intern_str("throw_fn");
        let mut intern_kind = |id: TypeId, kind: TypeKind| {
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts {
                    sized: true,
                    ..LayoutFacts::default()
                },
                meta: TypeMeta::default(),
                js: JsFacts {
                    int: None,
                    is_indirect: false,
                    needs_clone: false,
                    crosses_transparent_union: false,
                    transparent: None,
                    peeled: id,
                    unsized_tail: None,
                    enum_repr: None,
                    is_primitive_enum: false,
                    pointer_form: None,
                    byte_element: false,
                    fields: Vec::new(),
                },
            });
        };
        intern_kind(fn_ptr, TypeKind::FnPtr { sig: SigId(0) });
        intern_kind(
            pure_fndef,
            TypeKind::FnDef {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 150,
                },
                sig: SigId(0),
                instance: Some(DirectItemRef {
                    item: item_id(150),
                    link_name: pure_str,
                }),
            },
        );
        intern_kind(
            throw_fndef,
            TypeKind::FnDef {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 151,
                },
                sig: SigId(0),
                instance: Some(DirectItemRef {
                    item: item_id(151),
                    link_name: throw_str,
                }),
            },
        );
        (unit, fn_ptr, pure_fndef, throw_fndef)
    }

    // Case A: `ConstTree::Global::Function` (`scan.named`) points to a throwing fn while
    // `fn_pointer_targets[fn_ptr]` only sees `pure_fn`.
    {
        let mut pure_interns = Interns::new();
        let (unit_p, _, _, _) = intern_fn_types(&mut pure_interns);
        let mut pb = FuncBuilder::new(
            item_id(150),
            Signature {
                arguments: Vec::new(),
                result: unit_p,
                abi: AbiSignature::default(),
            },
        );
        pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let pure_fn = pb.finish();

        let mut throw_interns = Interns::new();
        let (unit_t, _, _, _) = intern_fn_types(&mut throw_interns);
        let host_throw = throw_interns.intern_str("host_throw");
        let mut tb = FuncBuilder::new(
            item_id(151),
            Signature {
                arguments: Vec::new(),
                result: unit_t,
                abi: AbiSignature::default(),
            },
        );
        tb.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: Callee::Runtime {
                    member: host_throw,
                    sysroot: false,
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
            O,
        );
        tb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let throw_fn = tb.finish();

        let mut drop_interns = Interns::new();
        let unit_d = unit_types(&mut drop_interns);
        let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

        let mut caller_interns = Interns::new();
        let (unit_c, fn_ptr, pure_fndef, _throw_fndef) = intern_fn_types(&mut caller_interns);
        let drop_str = caller_interns.intern_str("real_drop");
        let throw_link = caller_interns.intern_str("throw_fn");
        let mut cb = FuncBuilder::new(
            item_id(152),
            Signature {
                arguments: Vec::new(),
                result: unit_c,
                abi: AbiSignature::default(),
            },
        );
        let b0 = FuncBuilder::ENTRY;
        let b_norm = cb.block();
        let b_unw = cb.block();
        let pure_val = cb.op(b0, OpKind::Const(ConstTree::Unit), pure_fndef, O);
        let _reified = cb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: pure_val,
                from: pure_fndef,
                to: fn_ptr,
            },
            fn_ptr,
            O,
        );
        let const_throw_ptr = cb.op(
            b0,
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Function {
                    item: item_id(151),
                    link_name: throw_link,
                },
                offset: 0,
            }),
            fn_ptr,
            O,
        );
        let drop_cell = cb.cell(pure_fndef, false, O);
        cb.effect(b0, OpKind::CellAlloc(drop_cell), O);
        cb.invoke_effect(
            b0,
            OpKind::Call {
                callee: Callee::Indirect { signature: fn_ptr },
                function: Some(const_throw_ptr),
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
            O,
            (b_norm, Vec::new()),
            (b_unw, Vec::new()),
        );
        cb.terminate(b_norm, RTerm::Return(None));
        cb.effect(
            b_unw,
            OpKind::Drop {
                root: crate::jir::repr::Root::Cell(drop_cell),
                path: Vec::new(),
                glue: DropGlue::Direct {
                    item: item_id(102),
                    link_name: drop_str,
                },
            },
            O,
        );
        cb.terminate(b_unw, RTerm::Throw(None));
        let caller = cb.finish();

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("pure_fn".to_owned()),
            test_item("pure_fn", pure_interns),
        );
        table.insert(
            JsName::new("throw_fn".to_owned()),
            test_item("throw_fn", throw_interns),
        );
        table.insert(
            JsName::new("real_drop".to_owned()),
            test_item("real_drop", drop_interns),
        );
        let caller_item = test_item("caller", caller_interns);
        let caller_interns_ref = caller_item.jir.interns().unwrap().clone();
        table.insert(JsName::new("caller".to_owned()), caller_item);

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("pure_fn".to_owned()), Ok(pure_fn));
        funcs.insert(JsName::new("throw_fn".to_owned()), Ok(throw_fn));
        funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
        funcs.insert(JsName::new("caller".to_owned()), Ok(caller.clone()));

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let stats = run_checked(&table, &mut funcs, &live, &[]);
        assert_eq!(
            stats.modified, 0,
            "ConstTree::Global::Function must block indirect prune"
        );
        assert!(
            witness::check_invoke_pruning(
                &caller,
                &caller_interns_ref,
                &[InvokePrunedSite {
                    block: FuncBuilder::ENTRY,
                    reason: InvokePruneReason::ProtectedOpCannotThrow,
                }],
                &table,
                &funcs,
                &live,
                &[],
            )
            .is_err(),
            "witness must reject indirect prune when scan.named throws"
        );
    }

    // Case B: Non-sysroot `Callee::Runtime { sysroot: false }` returns a `FnPtr`.
    {
        let mut pure_interns = Interns::new();
        let (unit_p, _, _, _) = intern_fn_types(&mut pure_interns);
        let mut pb = FuncBuilder::new(
            item_id(150),
            Signature {
                arguments: Vec::new(),
                result: unit_p,
                abi: AbiSignature::default(),
            },
        );
        pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let pure_fn = pb.finish();

        let mut drop_interns = Interns::new();
        let unit_d = unit_types(&mut drop_interns);
        let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

        let mut caller_interns = Interns::new();
        let (unit_c, fn_ptr, pure_fndef, _) = intern_fn_types(&mut caller_interns);
        let drop_str = caller_interns.intern_str("real_drop");
        let get_cb = caller_interns.intern_str("get_host_cb");
        let mut cb = FuncBuilder::new(
            item_id(153),
            Signature {
                arguments: Vec::new(),
                result: unit_c,
                abi: AbiSignature::default(),
            },
        );
        let b0 = FuncBuilder::ENTRY;
        let b1 = cb.block();
        let b_norm = cb.block();
        let b_unw = cb.block();
        let pure_val = cb.op(b0, OpKind::Const(ConstTree::Unit), pure_fndef, O);
        let _reified = cb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: pure_val,
                from: pure_fndef,
                to: fn_ptr,
            },
            fn_ptr,
            O,
        );
        let ext_ptr = cb.op(
            b0,
            OpKind::Call {
                callee: Callee::Runtime {
                    member: get_cb,
                    sysroot: false,
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
            fn_ptr,
            O,
        );
        let drop_cell = cb.cell(pure_fndef, false, O);
        cb.effect(b0, OpKind::CellAlloc(drop_cell), O);
        cb.terminate(b0, RTerm::Goto(b1, Vec::new()));
        cb.invoke_effect(
            b1,
            OpKind::Call {
                callee: Callee::Indirect { signature: fn_ptr },
                function: Some(ext_ptr),
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
            O,
            (b_norm, Vec::new()),
            (b_unw, Vec::new()),
        );
        cb.terminate(b_norm, RTerm::Return(None));
        cb.effect(
            b_unw,
            OpKind::Drop {
                root: crate::jir::repr::Root::Cell(drop_cell),
                path: Vec::new(),
                glue: DropGlue::Direct {
                    item: item_id(102),
                    link_name: drop_str,
                },
            },
            O,
        );
        cb.terminate(b_unw, RTerm::Throw(None));
        let caller = cb.finish();

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("pure_fn".to_owned()),
            test_item("pure_fn", pure_interns),
        );
        table.insert(
            JsName::new("real_drop".to_owned()),
            test_item("real_drop", drop_interns),
        );
        let caller_item = test_item("caller", caller_interns);
        let caller_interns_ref = caller_item.jir.interns().unwrap().clone();
        table.insert(JsName::new("caller".to_owned()), caller_item);

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("pure_fn".to_owned()), Ok(pure_fn));
        funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
        funcs.insert(JsName::new("caller".to_owned()), Ok(caller.clone()));

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let stats = run_checked(&table, &mut funcs, &live, &[]);
        assert_eq!(
            stats.modified, 0,
            "external fn ptr from non-sysroot runtime must block indirect prune"
        );
        assert!(
            witness::check_invoke_pruning(
                &caller,
                &caller_interns_ref,
                &[InvokePrunedSite {
                    block: b1,
                    reason: InvokePruneReason::ProtectedOpCannotThrow,
                }],
                &table,
                &funcs,
                &live,
                &[],
            )
            .is_err(),
            "witness must reject indirect prune when external runtime fn returns fn ptr"
        );
    }
}

#[test]
fn preserves_throwing_intrinsics_marker_direct_and_allows_swallowing_callee() {
    use crate::jir::semantic::ConstTree;

    // 1) `catch_unwind` (fallback: None), `const_eval_select` (throwing runtime arm), and
    //    marker-named `Callee::Direct` (host: None) are NOT pruned and rejected by witness.
    {
        let mut throw_interns = Interns::new();
        let unit_t = unit_types(&mut throw_interns);
        let host_throw = throw_interns.intern_str("host_throw");
        let mut tb = FuncBuilder::new(
            item_id(160),
            Signature {
                arguments: Vec::new(),
                result: unit_t,
                abi: AbiSignature::default(),
            },
        );
        tb.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: Callee::Runtime {
                    member: host_throw,
                    sysroot: false,
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
            O,
        );
        tb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let throw_fn = tb.finish();

        let mut drop_interns = Interns::new();
        let unit_d = unit_types(&mut drop_interns);
        let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

        let mut caller_interns = Interns::new();
        let unit_c = unit_types(&mut caller_interns);
        let throw_fndef = TypeId(1);
        let throw_str = caller_interns.intern_str("throw_fn");
        caller_interns.intern_type(TypeDescriptor {
            id: throw_fndef,
            name: None,
            kind: TypeKind::FnDef {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 160,
                },
                sig: crate::jir::interns::SigId(0),
                instance: Some(crate::jir::semantic::DirectItemRef {
                    item: item_id(160),
                    link_name: throw_str,
                }),
            },
            layout: LayoutFacts {
                sized: true,
                zst: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: throw_fndef,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        let catch_name = caller_interns.intern_str("catch_unwind");
        let ces_name = caller_interns.intern_str("const_eval_select");
        let marker_name = caller_interns.intern_str("rcgjs.host.invoke");
        let drop_str = caller_interns.intern_str("real_drop");

        let mut cb = FuncBuilder::new(
            item_id(161),
            Signature {
                arguments: Vec::new(),
                result: unit_c,
                abi: AbiSignature::default(),
            },
        );
        let b0 = FuncBuilder::ENTRY;
        let b1 = cb.block();
        let b2 = cb.block();
        let b_done = cb.block();
        let b_unw = cb.block();
        let unit_val = cb.op(b0, OpKind::Const(ConstTree::Unit), unit_c, O);
        let fn_val = cb.op(b0, OpKind::Const(ConstTree::Unit), throw_fndef, O);
        cb.invoke_effect(
            b0,
            OpKind::Intrinsic {
                name: catch_name,
                types: Vec::new(),
                fallback: None,
                args: vec![unit_val, unit_val],
                track_caller: CallerLocation::None,
            },
            O,
            (b1, Vec::new()),
            (b_unw, Vec::new()),
        );
        cb.invoke_effect(
            b1,
            OpKind::Intrinsic {
                name: ces_name,
                types: Vec::new(),
                fallback: None,
                args: vec![unit_val, fn_val, fn_val],
                track_caller: CallerLocation::None,
            },
            O,
            (b2, Vec::new()),
            (b_unw, Vec::new()),
        );
        cb.invoke_effect(
            b2,
            OpKind::Call {
                callee: Callee::Direct {
                    item: item_id(162),
                    link_name: marker_name,
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
            O,
            (b_done, Vec::new()),
            (b_unw, Vec::new()),
        );
        cb.terminate(b_done, RTerm::Return(None));
        let drop_cell = cb.cell(unit_c, false, O);
        cb.effect(b_unw, OpKind::CellAlloc(drop_cell), O);
        cb.effect(
            b_unw,
            OpKind::Drop {
                root: crate::jir::repr::Root::Cell(drop_cell),
                path: Vec::new(),
                glue: DropGlue::Direct {
                    item: item_id(102),
                    link_name: drop_str,
                },
            },
            O,
        );
        cb.terminate(b_unw, RTerm::Throw(None));
        let caller = cb.finish();

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("throw_fn".to_owned()),
            test_item("throw_fn", throw_interns),
        );
        table.insert(
            JsName::new("real_drop".to_owned()),
            test_item("real_drop", drop_interns),
        );
        let caller_item = test_item("caller", caller_interns);
        let caller_interns_ref = caller_item.jir.interns().unwrap().clone();
        table.insert(JsName::new("caller".to_owned()), caller_item);

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("throw_fn".to_owned()), Ok(throw_fn));
        funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
        funcs.insert(JsName::new("caller".to_owned()), Ok(caller.clone()));

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let stats = run_checked(&table, &mut funcs, &live, &[]);
        assert_eq!(stats.modified, 0);
        for bb in [b0, b1, b2] {
            assert!(
                witness::check_invoke_pruning(
                    &caller,
                    &caller_interns_ref,
                    &[InvokePrunedSite {
                        block: bb,
                        reason: InvokePruneReason::ProtectedOpCannotThrow,
                    }],
                    &table,
                    &funcs,
                    &live,
                    &[],
                )
                .is_err(),
                "witness must reject throwing intrinsic/marker at bb{}",
                bb.0
            );
        }
    }

    // 2) A callee that catches and swallows a throwing `Host` op on its own `Invoke` unwind
    //    edge (returning `Return(None)` without `Throw`) MUST pass `witness::check_invoke_pruning`
    //    with `witnesses_recorded == 1, witnesses_failed == 0`.
    {
        let mut sw_interns = Interns::new();
        let unit_sw = unit_types(&mut sw_interns);
        let sec_id = sw_interns.intern_str("rcgjs.host.invoke");
        let mut sb = FuncBuilder::new(
            item_id(170),
            Signature {
                arguments: Vec::new(),
                result: unit_sw,
                abi: AbiSignature::default(),
            },
        );
        let s0 = FuncBuilder::ENTRY;
        let s_norm = sb.block();
        let s_unw = sb.block();
        sb.invoke_effect(
            s0,
            OpKind::Host {
                payload: HostPayload::Marker {
                    section: sec_id,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 170,
                    },
                    helpers: Vec::new(),
                },
                args: Vec::new(),
            },
            O,
            (s_norm, Vec::new()),
            (s_unw, Vec::new()),
        );
        sb.terminate(s_norm, RTerm::Return(None));
        sb.terminate(s_unw, RTerm::Return(None));
        let swallower = sb.finish();

        let mut caller_interns = Interns::new();
        let unit_c = unit_types(&mut caller_interns);
        let sw_str = caller_interns.intern_str("swallower");
        let mut cb = FuncBuilder::new(
            item_id(171),
            Signature {
                arguments: Vec::new(),
                result: unit_c,
                abi: AbiSignature::default(),
            },
        );
        let c0 = FuncBuilder::ENTRY;
        let c_norm = cb.block();
        let c_unw = cb.block();
        cb.invoke_effect(
            c0,
            OpKind::Call {
                callee: Callee::Direct {
                    item: item_id(170),
                    link_name: sw_str,
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
            O,
            (c_norm, Vec::new()),
            (c_unw, Vec::new()),
        );
        cb.terminate(c_norm, RTerm::Return(None));
        cb.terminate(c_unw, RTerm::Throw(None));
        let caller = cb.finish();

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("swallower".to_owned()),
            test_item("swallower", sw_interns),
        );
        table.insert(
            JsName::new("caller".to_owned()),
            test_item("caller", caller_interns),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("swallower".to_owned()), Ok(swallower));
        funcs.insert(JsName::new("caller".to_owned()), Ok(caller));

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let stats = run_checked(&table, &mut funcs, &live, &[]);
        assert_eq!(stats.modified, 1);
        assert_eq!(stats.witnesses_recorded, 1);
        assert_eq!(stats.witnesses_failed, 0);
        assert!(!funcs[&JsName::new("caller".to_owned())]
            .as_ref()
            .unwrap()
            .has_invoke());
    }
}

#[test]
fn alloc_shim_invoke_with_non_noop_drop_prunes_default_and_preserves_custom_and_conflict() {
    let rust_alloc_name = "_RNvCsxyz_7___rustc12___rust_alloc";
    for direct_to_alloc in [false, true] {
        for provider in [
            AllocatorProvider::Default,
            AllocatorProvider::Custom,
            AllocatorProvider::Conflict,
        ] {
            let mut drop_interns = Interns::new();
            let unit_d = unit_types(&mut drop_interns);
            let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

            let mut leaf_interns = Interns::new();
            let unit_leaf = unit_types(&mut leaf_interns);
            let rust_alloc_leaf_sym = leaf_interns.intern_str(rust_alloc_name);
            let mut lb = FuncBuilder::new(
                item_id(180),
                Signature {
                    arguments: Vec::new(),
                    result: unit_leaf,
                    abi: AbiSignature::default(),
                },
            );
            lb.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: Callee::Foreign {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 181,
                        },
                        symbol: rust_alloc_leaf_sym,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
                O,
            );
            lb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            let non_throwing_alloc_fn = lb.finish();

            let mut caller_interns = Interns::new();
            let unit_c = unit_types(&mut caller_interns);
            let callee = if direct_to_alloc {
                let alloc_sym = caller_interns.intern_str(rust_alloc_name);
                Callee::Foreign {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 181,
                    },
                    symbol: alloc_sym,
                }
            } else {
                let wrapper_sym = caller_interns.intern_str("non_throwing_alloc_fn");
                Callee::Direct {
                    item: item_id(180),
                    link_name: wrapper_sym,
                }
            };
            let caller =
                build_caller_with_cleanup_drop(&mut caller_interns, unit_c, callee, "real_drop");

            let mut alloc_shim_item = test_item(rust_alloc_name, Interns::new());
            alloc_shim_item.kind = ItemKind::Alloc;
            alloc_shim_item.allocator_provider = provider;

            let mut table = BTreeMap::new();
            table.insert(JsName::new(rust_alloc_name.to_owned()), alloc_shim_item);
            table.insert(
                JsName::new("real_drop".to_owned()),
                test_item("real_drop", drop_interns),
            );
            if !direct_to_alloc {
                table.insert(
                    JsName::new("non_throwing_alloc_fn".to_owned()),
                    test_item("non_throwing_alloc_fn", leaf_interns),
                );
            }
            let caller_item = test_item("caller", caller_interns);
            let caller_interns_ref = caller_item.jir.interns().unwrap().clone();
            table.insert(JsName::new("caller".to_owned()), caller_item);

            let mut funcs = BTreeMap::new();
            funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
            if !direct_to_alloc {
                funcs.insert(
                    JsName::new("non_throwing_alloc_fn".to_owned()),
                    Ok(non_throwing_alloc_fn),
                );
            }
            funcs.insert(JsName::new("caller".to_owned()), Ok(caller.clone()));

            let live: BTreeSet<JsName> = table.keys().cloned().collect();
            let stats = run_checked(&table, &mut funcs, &live, &[]);
            let updated = funcs[&JsName::new("caller".to_owned())].as_ref().unwrap();
            if provider == AllocatorProvider::Default {
                assert_eq!(
                    stats.modified, 1,
                    "default allocator alloc invoke must prune (direct={direct_to_alloc})"
                );
                assert_eq!(stats.witnesses_recorded, 1);
                assert_eq!(stats.witnesses_failed, 0);
                assert!(
                    !updated.has_invoke(),
                    "default allocator caller must have zero remaining Invoke (direct={direct_to_alloc})"
                );
            } else {
                assert_eq!(
                    stats.modified, 0,
                    "custom/conflict allocator alloc invoke must NOT prune ({provider:?}, direct={direct_to_alloc})"
                );
                assert!(updated.has_invoke());
                let forged = [InvokePrunedSite {
                    block: FuncBuilder::ENTRY,
                    reason: InvokePruneReason::ProtectedOpCannotThrow,
                }];
                assert!(
                    witness::check_invoke_pruning(
                        &caller,
                        &caller_interns_ref,
                        &forged,
                        &table,
                        &funcs,
                        &live,
                        &[],
                    )
                    .is_err(),
                    "forged ProtectedOpCannotThrow with {provider:?} must fail witness check"
                );
            }
        }
    }
}

fn semantic_body(item: ItemId, unit: TypeId, semantic: BodySemantic) -> crate::jir::Body {
    crate::jir::Body {
        item,
        kind: BodyKind::Function {
            locals: Default::default(),
            blocks: Default::default(),
        },
        semantic,
        signature: Signature {
            arguments: Vec::new(),
            result: unit,
            abi: AbiSignature::default(),
        },
    }
}

#[test]
fn prunes_invoke_calling_semantic_panic_impl_even_when_it_throws_host_value() {
    // Real `#[panic_handler]` tagged with `BodySemantic::PanicImpl` calling a host throw:
    // emission wraps it in `try { ... } catch ($e) { throw __rt.abort_error($e); }`, so both
    // `prune_invoke` and the independent witness treat callers as non-host-throwing.
    let mut panic_interns = Interns::new();
    let unit_p = unit_types(&mut panic_interns);
    let host_throw = panic_interns.intern_str("rcgjs.host.throw");
    let mut pb = FuncBuilder::new(
        item_id(200),
        Signature {
            arguments: Vec::new(),
            result: unit_p,
            abi: AbiSignature::default(),
        },
    );
    pb.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(201),
                link_name: host_throw,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Host,
            host: Some(HostPayload::Marker {
                section: host_throw,
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 201,
                },
                helpers: Vec::new(),
            }),
        },
        O,
    );
    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let panic_fn = pb.finish();

    let mut drop_interns = Interns::new();
    let unit_d = unit_types(&mut drop_interns);
    let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

    let mut caller_interns = Interns::new();
    let unit_c = unit_types(&mut caller_interns);
    let panic_sym = caller_interns.intern_str("custom_panic_handler_symbol");
    let caller = build_caller_with_cleanup_drop(
        &mut caller_interns,
        unit_c,
        Callee::Foreign {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 200,
            },
            symbol: panic_sym,
        },
        "real_drop",
    );

    let mut panic_item = test_item("custom_panic_handler_symbol", panic_interns);
    panic_item.jir.body = Some(semantic_body(item_id(200), unit_p, BodySemantic::PanicImpl));

    let mut table = BTreeMap::new();
    table.insert(
        JsName::new("custom_panic_handler_symbol".to_owned()),
        panic_item,
    );
    table.insert(
        JsName::new("real_drop".to_owned()),
        test_item("real_drop", drop_interns),
    );
    table.insert(
        JsName::new("caller".to_owned()),
        test_item("caller", caller_interns),
    );

    let mut funcs = BTreeMap::new();
    funcs.insert(
        JsName::new("custom_panic_handler_symbol".to_owned()),
        Ok(panic_fn),
    );
    funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
    funcs.insert(JsName::new("caller".to_owned()), Ok(caller));

    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let stats = run_checked(&table, &mut funcs, &live, &[]);
    assert_eq!(stats.modified, 1);
    assert_eq!(stats.witnesses_recorded, 1);
    assert_eq!(stats.witnesses_failed, 0);
    assert!(!funcs[&JsName::new("caller".to_owned())]
        .as_ref()
        .unwrap()
        .has_invoke());
}

#[test]
fn prunes_map_markers_and_abort_host_op_and_rejects_unknown_map_marker() {
    for (marker, should_prune) in [
        ("new", true),
        ("len", true),
        ("clear", true),
        ("has", true),
        ("set", true),
        ("get", true),
        ("getmut", true),
        ("del", true),
        ("keys", true),
        ("evil_unknown", false),
    ] {
        let mut drop_interns = Interns::new();
        let unit_d = unit_types(&mut drop_interns);
        let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

        let mut caller_interns = Interns::new();
        let unit_c = unit_types(&mut caller_interns);
        let marker_str = caller_interns.intern_str(marker);
        let drop_str = caller_interns.intern_str("real_drop");
        let mut cb = FuncBuilder::new(
            item_id(210),
            Signature {
                arguments: Vec::new(),
                result: unit_c,
                abi: AbiSignature::default(),
            },
        );
        let entry = FuncBuilder::ENTRY;
        let normal = cb.block();
        let unwind = cb.block();
        cb.invoke_effect(
            entry,
            OpKind::Call {
                callee: Callee::Direct {
                    item: item_id(211),
                    link_name: marker_str,
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host,
                host: Some(HostPayload::Map { marker: marker_str }),
            },
            O,
            (normal, Vec::new()),
            (unwind, Vec::new()),
        );
        cb.terminate(normal, RTerm::Return(None));
        let drop_cell = cb.cell(unit_c, false, O);
        cb.effect(unwind, OpKind::CellAlloc(drop_cell), O);
        cb.effect(
            unwind,
            OpKind::Drop {
                root: crate::jir::repr::Root::Cell(drop_cell),
                path: Vec::new(),
                glue: DropGlue::Direct {
                    item: item_id(212),
                    link_name: drop_str,
                },
            },
            O,
        );
        cb.terminate(unwind, RTerm::Throw(None));
        let caller = cb.finish();

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("real_drop".to_owned()),
            test_item("real_drop", drop_interns),
        );
        let caller_item = test_item("caller", caller_interns);
        let caller_interns_ref = caller_item.jir.interns().unwrap().clone();
        table.insert(JsName::new("caller".to_owned()), caller_item);

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
        funcs.insert(JsName::new("caller".to_owned()), Ok(caller.clone()));

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let stats = run_checked(&table, &mut funcs, &live, &[]);
        let updated = funcs[&JsName::new("caller".to_owned())].as_ref().unwrap();
        if should_prune {
            assert_eq!(stats.modified, 1, "map marker `{marker}` must prune");
            assert_eq!(stats.witnesses_failed, 0);
            assert!(!updated.has_invoke());
        } else {
            assert_eq!(
                stats.modified, 0,
                "unknown map marker `{marker}` must NOT prune"
            );
            assert!(updated.has_invoke());
            let forged = [InvokePrunedSite {
                block: FuncBuilder::ENTRY,
                reason: InvokePruneReason::ProtectedOpCannotThrow,
            }];
            assert!(witness::check_invoke_pruning(
                &caller,
                &caller_interns_ref,
                &forged,
                &table,
                &funcs,
                &live,
                &[],
            )
            .is_err());
        }
    }
}

#[test]
fn audited_sysroot_bstr_and_ptr_helpers_prune_while_throwing_bstr_helpers_stay_preserved() {
    let safe_helpers = [
        "bstr_bytes",
        "bstr_of",
        "bstr_in",
        "bstr_out",
        "bstr_boundary",
        "bstr_get",
        "bstr_get_from",
        "bstr_get_to",
        "bytes_is_ascii",
        "bstr_trim",
        "bstr_trim_start",
        "bstr_trim_end",
        "unscale_scalar",
        "unscale_uninit",
        "compare_bytes",
        "tail_slice",
        "unwindow",
        "unwindow_slice",
        "array_ref",
        "map_new",
        "map_has",
        "map_get",
        "map_set",
        "map_del",
        "map_len",
        "map_clear",
        "map_keys",
        "map_values",
    ];
    let unsafe_helpers = [
        "bstr_utf8_bytes",
        "bstr_str_in",
        "bstr_ref",
        "bstr_ref_in",
        "bstr_sub",
        "bstr_sub_from",
        "bstr_sub_to",
        "u8array_length",
        "u8array_into_bytes",
    ];
    for (sym, should_prune) in safe_helpers
        .iter()
        .map(|&s| (s, true))
        .chain(unsafe_helpers.iter().map(|&s| (s, false)))
    {
        let mut drop_interns = Interns::new();
        let unit_d = unit_types(&mut drop_interns);
        let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

        let mut caller_interns = Interns::new();
        let unit_c = unit_types(&mut caller_interns);
        let sym_id = caller_interns.intern_str(sym);
        let caller = build_caller_with_cleanup_drop(
            &mut caller_interns,
            unit_c,
            Callee::Runtime {
                member: sym_id,
                sysroot: true,
            },
            "real_drop",
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("real_drop".to_owned()),
            test_item("real_drop", drop_interns),
        );
        let caller_item = test_item("caller", caller_interns);
        let caller_interns_ref = caller_item.jir.interns().unwrap().clone();
        table.insert(JsName::new("caller".to_owned()), caller_item);

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
        funcs.insert(JsName::new("caller".to_owned()), Ok(caller.clone()));

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let stats = run_checked(&table, &mut funcs, &live, &[]);
        let updated = funcs[&JsName::new("caller".to_owned())].as_ref().unwrap();
        if should_prune {
            assert_eq!(
                stats.modified, 1,
                "audited sysroot helper `{sym}` must prune"
            );
            assert_eq!(stats.witnesses_failed, 0);
            assert!(!updated.has_invoke());
        } else {
            assert_eq!(
                stats.modified, 0,
                "throwing/callback sysroot helper `{sym}` must NOT prune"
            );
            assert!(updated.has_invoke());
            let forged = [InvokePrunedSite {
                block: FuncBuilder::ENTRY,
                reason: InvokePruneReason::ProtectedOpCannotThrow,
            }];
            assert!(witness::check_invoke_pruning(
                &caller,
                &caller_interns_ref,
                &forged,
                &table,
                &funcs,
                &live,
                &[],
            )
            .is_err());
        }
    }
}

#[test]
fn prunes_branching_cleanup_dag_with_switch_cell_ops_and_diamond_merge() {
    use crate::jir::semantic::ConstTree;
    use crate::jir::types::{IntFacts, IntRepr};

    let sig = |result| Signature {
        arguments: Vec::new(),
        result,
        abi: AbiSignature::default(),
    };
    let mut noop_b = FuncBuilder::new(item_id(20), sig(UNIT));
    noop_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let noop_fn = noop_b.finish();

    let mut interns = Interns::new();
    let unit_ty = unit_types(&mut interns);
    let bool_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let ref_unit_ty = TypeId(4);
    interns.intern_type(TypeDescriptor {
        id: bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts {
            size: Some(1),
            sized: true,
            ..LayoutFacts::default()
        },
        meta: TypeMeta::default(),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: bool_ty,
            unsized_tail: None,
            enum_repr: None,
            is_primitive_enum: false,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    interns.intern_type(TypeDescriptor {
        id: u8_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            bits: 8,
        },
        layout: LayoutFacts {
            size: Some(1),
            sized: true,
            ..LayoutFacts::default()
        },
        meta: TypeMeta::default(),
        js: JsFacts {
            int: Some(IntFacts {
                signed: false,
                bits: 8,
                repr: IntRepr::Number,
            }),
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: u8_ty,
            unsized_tail: None,
            enum_repr: None,
            is_primitive_enum: false,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    interns.intern_type(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            bits: 32,
        },
        layout: LayoutFacts {
            size: Some(4),
            sized: true,
            ..LayoutFacts::default()
        },
        meta: TypeMeta::default(),
        js: JsFacts {
            int: Some(IntFacts {
                signed: false,
                bits: 32,
                repr: IntRepr::Number,
            }),
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: u32_ty,
            unsized_tail: None,
            enum_repr: None,
            is_primitive_enum: false,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    interns.intern_type(TypeDescriptor {
        id: ref_unit_ty,
        name: None,
        kind: TypeKind::Reference {
            pointee: unit_ty,
            mutable: false,
        },
        layout: LayoutFacts {
            size: Some(4),
            sized: true,
            ..LayoutFacts::default()
        },
        meta: TypeMeta::default(),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: ref_unit_ty,
            unsized_tail: None,
            enum_repr: None,
            is_primitive_enum: false,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });

    let noop_str = interns.intern_str("noop_drop");
    let throwing_host = HostPayload::Marker {
        section: interns.intern_str("rcgjs.host.invoke"),
        def: DefinitionId {
            crate_id: 0,
            local_hash: 51,
        },
        helpers: Vec::new(),
    };

    let mut cb = FuncBuilder::new(item_id(21), sig(unit_ty));
    let flag_cell = cb.cell(bool_ty, false, O);
    let unit_cell = cb.cell(unit_ty, false, O);
    cb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(unit_cell), O);
    let unit_val = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Unit),
        unit_ty,
        O,
    );
    let init_flag = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 }),
        bool_ty,
        O,
    );
    cb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(flag_cell), O);
    cb.effect(
        FuncBuilder::ENTRY,
        OpKind::CellStore {
            cell: flag_cell,
            v: init_flag,
        },
        O,
    );
    let b_done = cb.block();
    let u_entry = cb.block();
    let u_left = cb.block();
    let u_right = cb.block();
    let u_merge = cb.block();
    cb.invoke_effect(
        FuncBuilder::ENTRY,
        OpKind::Host {
            payload: throwing_host,
            args: Vec::new(),
        },
        O,
        (b_done, Vec::new()),
        (u_entry, Vec::new()),
    );
    cb.terminate(b_done, RTerm::Return(None));

    // Cleanup DAG entry: reads & clears unescaped drop-flag cell, runs pure flag ops,
    // BorrowView/Field/Discriminant, and switches to two arms that merge before Throw(None).
    let loaded = cb.op(u_entry, OpKind::CellLoad(flag_cell), bool_ty, O);
    let zero_bool = cb.op(
        u_entry,
        OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 }),
        bool_ty,
        O,
    );
    cb.effect(
        u_entry,
        OpKind::CellStore {
            cell: flag_cell,
            v: zero_bool,
        },
        O,
    );
    let inverted = cb.op(
        u_entry,
        OpKind::Unary {
            op: UnaryOp::Not,
            v: loaded,
            ty: bool_ty,
        },
        bool_ty,
        O,
    );
    let widened = cb.op(
        u_entry,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: inverted,
            from: bool_ty,
            to: u8_ty,
        },
        u8_ty,
        O,
    );
    let mask = cb.op(
        u_entry,
        OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 }),
        u8_ty,
        O,
    );
    let masked = cb.op(
        u_entry,
        OpKind::Binary {
            op: BinaryOp::BitAnd,
            l: widened,
            r: mask,
            ty: u8_ty,
        },
        u8_ty,
        O,
    );
    let _view = cb.op(
        u_entry,
        OpKind::BorrowView {
            root: Root::Cell(unit_cell),
            path: Vec::new(),
            mutable: false,
        },
        ref_unit_ty,
        O,
    );
    let _field = cb.op(
        u_entry,
        OpKind::Field {
            base: unit_val,
            variant: None,
            field: 0,
        },
        unit_ty,
        O,
    );
    let _discr = cb.op(u_entry, OpKind::Discriminant(unit_val), u32_ty, O);
    cb.terminate(
        u_entry,
        RTerm::Switch {
            scrut: masked,
            scrut_ty: u8_ty,
            cases: vec![(1, u_left, Vec::new())],
            default: (u_right, Vec::new()),
        },
    );

    // Left arm: DropGlue::None + Callee::Nop -> Goto(u_merge).
    cb.effect(
        u_left,
        OpKind::Drop {
            root: Root::Cell(unit_cell),
            path: Vec::new(),
            glue: DropGlue::None,
        },
        O,
    );
    cb.effect(
        u_left,
        OpKind::Call {
            callee: Callee::Nop,
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
    );
    cb.terminate(u_left, RTerm::Goto(u_merge, Vec::new()));

    // Right arm: direct noop drop -> Goto(u_merge).
    cb.effect(
        u_right,
        OpKind::Drop {
            root: Root::Cell(unit_cell),
            path: Vec::new(),
            glue: DropGlue::Direct {
                item: item_id(20),
                link_name: noop_str,
            },
        },
        O,
    );
    cb.terminate(u_right, RTerm::Goto(u_merge, Vec::new()));

    // Diamond merge block -> Throw(None).
    cb.terminate(u_merge, RTerm::Throw(None));
    let caller = cb.finish();

    let mut table = BTreeMap::new();
    table.insert(JsName::new("noop_drop".to_owned()), {
        let mut noop_interns = Interns::new();
        unit_types(&mut noop_interns);
        test_item("noop_drop", noop_interns)
    });
    table.insert(
        JsName::new("caller".to_owned()),
        test_item("caller", interns),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::new("noop_drop".to_owned()), Ok(noop_fn));
    funcs.insert(JsName::new("caller".to_owned()), Ok(caller));

    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let stats = run_checked(&table, &mut funcs, &live, &[]);
    assert_eq!(stats.modified, 1, "branching pure cleanup DAG must prune");
    assert_eq!(stats.witnesses_failed, 0, "witness must accept pruned DAG");
    assert!(!funcs[&JsName::new("caller".to_owned())]
        .as_ref()
        .unwrap()
        .has_invoke());
}

#[test]
fn preserves_cleanup_dag_with_cycle_escaped_cell_store_non_noop_drop_return_or_div() {
    use crate::jir::semantic::ConstTree;
    use crate::jir::types::{IntFacts, IntRepr};

    #[derive(Clone, Copy, Debug)]
    enum BadCase {
        Cycle,
        EscapedCellStore,
        NonNoopDropInArm,
        ReturnInArm,
        DivOp,
        ThrowValue,
    }

    for case in [
        BadCase::Cycle,
        BadCase::EscapedCellStore,
        BadCase::NonNoopDropInArm,
        BadCase::ReturnInArm,
        BadCase::DivOp,
        BadCase::ThrowValue,
    ] {
        let mut drop_interns = Interns::new();
        let unit_d = unit_types(&mut drop_interns);
        let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

        let mut interns = Interns::new();
        let unit_ty = unit_types(&mut interns);
        let u32_ty = TypeId(1);
        let ref_u32_ty = TypeId(2);
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            layout: LayoutFacts {
                size: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: Some(IntFacts {
                    signed: false,
                    bits: 32,
                    repr: IntRepr::Number,
                }),
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: u32_ty,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });
        interns.intern_type(TypeDescriptor {
            id: ref_u32_ty,
            name: None,
            kind: TypeKind::Reference {
                pointee: u32_ty,
                mutable: true,
            },
            layout: LayoutFacts {
                size: Some(4),
                sized: true,
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: false,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: ref_u32_ty,
                unsized_tail: None,
                enum_repr: None,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        });

        let real_drop_str = interns.intern_str("real_drop");
        let throwing_host = HostPayload::Marker {
            section: interns.intern_str("rcgjs.host.invoke"),
            def: DefinitionId {
                crate_id: 0,
                local_hash: 52,
            },
            helpers: Vec::new(),
        };

        let mut cb = FuncBuilder::new(
            item_id(22),
            Signature {
                arguments: Vec::new(),
                result: unit_ty,
                abi: AbiSignature::default(),
            },
        );
        let _unit_val = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            unit_ty,
            O,
        );
        let one = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 4 }),
            u32_ty,
            O,
        );
        let escaped_cell = cb.cell(u32_ty, true, O);
        if matches!(case, BadCase::EscapedCellStore) {
            cb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(escaped_cell), O);
            let _escaped_ref = cb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(escaped_cell),
                    path: Vec::new(),
                    mutable: true,
                },
                ref_u32_ty,
                O,
            );
        }
        let b_done = cb.block();
        let u0 = cb.block();
        let u1 = cb.block();
        let u2 = cb.block();
        cb.invoke_effect(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload: throwing_host,
                args: Vec::new(),
            },
            O,
            (b_done, Vec::new()),
            (u0, Vec::new()),
        );
        cb.terminate(b_done, RTerm::Return(None));

        match case {
            BadCase::Cycle => {
                cb.terminate(
                    u0,
                    RTerm::Switch {
                        scrut: one,
                        scrut_ty: u32_ty,
                        cases: vec![(1, u1, Vec::new())],
                        default: (u2, Vec::new()),
                    },
                );
                cb.terminate(u1, RTerm::Goto(u0, Vec::new()));
                cb.terminate(u2, RTerm::Throw(None));
            }
            BadCase::EscapedCellStore => {
                cb.effect(
                    u0,
                    OpKind::CellStore {
                        cell: escaped_cell,
                        v: one,
                    },
                    O,
                );
                cb.terminate(u0, RTerm::Throw(None));
                cb.terminate(u1, RTerm::Throw(None));
                cb.terminate(u2, RTerm::Throw(None));
            }
            BadCase::NonNoopDropInArm => {
                cb.terminate(
                    u0,
                    RTerm::Switch {
                        scrut: one,
                        scrut_ty: u32_ty,
                        cases: vec![(1, u1, Vec::new())],
                        default: (u2, Vec::new()),
                    },
                );
                let drop_cell = cb.cell(unit_ty, false, O);
                cb.effect(u1, OpKind::CellAlloc(drop_cell), O);
                cb.effect(
                    u1,
                    OpKind::Drop {
                        root: Root::Cell(drop_cell),
                        path: Vec::new(),
                        glue: DropGlue::Direct {
                            item: item_id(99),
                            link_name: real_drop_str,
                        },
                    },
                    O,
                );
                cb.terminate(u1, RTerm::Throw(None));
                cb.terminate(u2, RTerm::Throw(None));
            }
            BadCase::ReturnInArm => {
                cb.terminate(
                    u0,
                    RTerm::Switch {
                        scrut: one,
                        scrut_ty: u32_ty,
                        cases: vec![(1, u1, Vec::new())],
                        default: (u2, Vec::new()),
                    },
                );
                cb.terminate(u1, RTerm::Return(None));
                cb.terminate(u2, RTerm::Throw(None));
            }
            BadCase::DivOp => {
                let _q = cb.op(
                    u0,
                    OpKind::Binary {
                        op: BinaryOp::Div,
                        l: one,
                        r: one,
                        ty: u32_ty,
                    },
                    u32_ty,
                    O,
                );
                cb.terminate(u0, RTerm::Throw(None));
                cb.terminate(u1, RTerm::Throw(None));
                cb.terminate(u2, RTerm::Throw(None));
            }
            BadCase::ThrowValue => {
                cb.terminate(u0, RTerm::Throw(Some(one)));
                cb.terminate(u1, RTerm::Throw(None));
                cb.terminate(u2, RTerm::Throw(None));
            }
        }

        let caller = cb.finish();
        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("real_drop".to_owned()),
            test_item("real_drop", drop_interns),
        );
        let caller_item = test_item("caller", interns);
        let caller_interns_ref = caller_item.jir.interns().unwrap().clone();
        table.insert(JsName::new("caller".to_owned()), caller_item);

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
        funcs.insert(JsName::new("caller".to_owned()), Ok(caller.clone()));

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let stats = run_checked(&table, &mut funcs, &live, &[]);
        assert_eq!(
            stats.modified, 0,
            "unsafe cleanup DAG {case:?} must NOT prune"
        );
        assert!(funcs[&JsName::new("caller".to_owned())]
            .as_ref()
            .unwrap()
            .has_invoke());

        let forged = [InvokePrunedSite {
            block: FuncBuilder::ENTRY,
            reason: InvokePruneReason::NoopUnwindChain,
        }];
        assert!(
            witness::check_invoke_pruning(
                &caller,
                &caller_interns_ref,
                &forged,
                &table,
                &funcs,
                &live,
                &[],
            )
            .is_err(),
            "witness must reject forged NoopUnwindChain for {case:?}"
        );
    }
}

#[test]
fn monomorphic_typed_array_nv_helpers_prune_with_witness_parity() {
    let nv_helpers = [
        "nv_grow_u8",
        "nv_grow_i8",
        "nv_grow_u16",
        "nv_grow_i16",
        "nv_grow_u32",
        "nv_grow_i32",
        "nv_grow_f32",
        "nv_grow_f64",
        "nv_with_cap_u8",
        "nv_with_cap_i8",
        "nv_with_cap_u16",
        "nv_with_cap_i16",
        "nv_with_cap_u32",
        "nv_with_cap_i32",
        "nv_with_cap_f32",
        "nv_with_cap_f64",
        "nv_zeroed_u8",
        "nv_zeroed_i8",
        "nv_zeroed_u16",
        "nv_zeroed_i16",
        "nv_zeroed_u32",
        "nv_zeroed_i32",
        "nv_zeroed_f32",
        "nv_zeroed_f64",
        "nv_resize_zero_ta",
    ];
    for sym in nv_helpers {
        let mut drop_interns = Interns::new();
        let unit_d = unit_types(&mut drop_interns);
        let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

        let mut caller_interns = Interns::new();
        let unit_c = unit_types(&mut caller_interns);
        let sym_id = caller_interns.intern_str(sym);
        let caller = build_caller_with_cleanup_drop(
            &mut caller_interns,
            unit_c,
            Callee::Runtime {
                member: sym_id,
                sysroot: true,
            },
            "real_drop",
        );

        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("real_drop".to_owned()),
            test_item("real_drop", drop_interns),
        );
        table.insert(
            JsName::new("caller".to_owned()),
            test_item("caller", caller_interns),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
        funcs.insert(JsName::new("caller".to_owned()), Ok(caller));

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let stats = run_checked(&table, &mut funcs, &live, &[]);
        assert_eq!(
            stats.modified, 1,
            "monomorphic TypedArray helper `{sym}` must prune"
        );
        assert_eq!(
            stats.witnesses_failed, 0,
            "witness must accept monomorphic TypedArray helper `{sym}`"
        );
    }
}

#[test]
fn preserves_invoke_calling_panic_impl_that_reaches_js_panic_error() {
    let mut panic_interns = Interns::new();
    let unit_p = unit_types(&mut panic_interns);
    let js_panic = panic_interns.intern_str("js_panic_error");
    let mut pb = FuncBuilder::new(
        item_id(210),
        Signature {
            arguments: Vec::new(),
            result: unit_p,
            abi: AbiSignature::default(),
        },
    );
    pb.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: Callee::Runtime {
                member: js_panic,
                sysroot: true,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
    );
    pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let panic_fn = pb.finish();

    let mut drop_interns = Interns::new();
    let unit_d = unit_types(&mut drop_interns);
    let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

    let mut caller_interns = Interns::new();
    let unit_c = unit_types(&mut caller_interns);
    let panic_sym = caller_interns.intern_str("std_panic_handler");
    let caller = build_caller_with_cleanup_drop(
        &mut caller_interns,
        unit_c,
        Callee::Direct {
            item: item_id(210),
            link_name: panic_sym,
        },
        "real_drop",
    );

    let mut panic_item = test_item("std_panic_handler", panic_interns);
    panic_item.jir.body = Some(semantic_body(item_id(210), unit_p, BodySemantic::PanicImpl));
    let caller_item = test_item("caller", caller_interns);
    let caller_interns_ref = caller_item.jir.interns().unwrap().clone();

    let mut table = BTreeMap::new();
    table.insert(JsName::new("std_panic_handler".to_owned()), panic_item);
    table.insert(
        JsName::new("real_drop".to_owned()),
        test_item("real_drop", drop_interns),
    );
    table.insert(JsName::new("caller".to_owned()), caller_item);

    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::new("std_panic_handler".to_owned()), Ok(panic_fn));
    funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
    funcs.insert(JsName::new("caller".to_owned()), Ok(caller.clone()));

    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let stats = run_checked(&table, &mut funcs, &live, &[]);
    assert_eq!(
        stats.modified, 0,
        "PanicImpl reaching js_panic_error throws a catchable Rust panic and must not prune"
    );
    let updated = funcs[&JsName::new("caller".to_owned())].as_ref().unwrap();
    assert!(updated.has_invoke());
    let forged = [InvokePrunedSite {
        block: FuncBuilder::ENTRY,
        reason: InvokePruneReason::ProtectedOpCannotThrow,
    }];
    assert!(
        witness::check_invoke_pruning(
            &caller,
            &caller_interns_ref,
            &forged,
            &table,
            &funcs,
            &live,
            &[],
        )
        .is_err(),
        "forged prune over catchable PanicImpl must fail witness check"
    );
}

#[test]
fn noop_unwind_chain_with_inner_noop_invoke_and_unreachable_arm_prunes_with_witness() {
    let mut interns = Interns::new();
    let unit_ty = unit_types(&mut interns);
    let u32_ty = TypeId(10);
    interns.types.insert(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            bits: 32,
        },
        layout: LayoutFacts::default(),
        meta: TypeMeta::default(),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: u32_ty,
            unsized_tail: None,
            enum_repr: None,
            is_primitive_enum: false,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    let throwing_host = HostPayload::Marker {
        section: interns.intern_str("rcgjs.host.invoke"),
        def: DefinitionId {
            crate_id: 0,
            local_hash: 53,
        },
        helpers: Vec::new(),
    };
    let mut cb = FuncBuilder::new(
        item_id(300),
        Signature {
            arguments: vec![u32_ty],
            result: unit_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let discr = cb.param(u32_ty, O);
    let drop_cell = cb.cell(unit_ty, false, O);
    cb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(drop_cell), O);
    let b_done = cb.block();
    let u_invoke_drop = cb.block();
    let u_switch = cb.block();
    let u_arm0 = cb.block();
    let u_unreach = cb.block();
    let u_resume = cb.block();
    let u_dead_abort = cb.block();

    cb.invoke_effect(
        FuncBuilder::ENTRY,
        OpKind::Host {
            payload: throwing_host,
            args: Vec::new(),
        },
        O,
        (b_done, Vec::new()),
        (u_invoke_drop, Vec::new()),
    );
    cb.terminate(b_done, RTerm::Return(None));

    // Cleanup block 1: inner `Invoke` whose protected op is `Drop { glue: None }`.
    let _casted = cb.op(
        u_invoke_drop,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: discr,
            from: u32_ty,
            to: u32_ty,
        },
        u32_ty,
        O,
    );
    cb.invoke_effect(
        u_invoke_drop,
        OpKind::Drop {
            root: Root::Cell(drop_cell),
            path: Vec::new(),
            glue: DropGlue::None,
        },
        O,
        (u_switch, Vec::new()),
        (u_dead_abort, Vec::new()),
    );
    cb.terminate(u_dead_abort, RTerm::Throw(None));

    // Cleanup block 2: exhaustive enum discriminant switch with unreachable default arm.
    cb.terminate(
        u_switch,
        RTerm::Switch {
            scrut: discr,
            scrut_ty: u32_ty,
            cases: vec![(0, u_arm0, Vec::new()), (1, u_resume, Vec::new())],
            default: (u_unreach, Vec::new()),
        },
    );
    let _agg = cb.op(
        u_arm0,
        OpKind::Aggregate {
            ty: unit_ty,
            variant: 0,
            active_field: None,
            fields: Vec::new(),
        },
        unit_ty,
        O,
    );
    cb.terminate(u_arm0, RTerm::Goto(u_resume, Vec::new()));
    cb.terminate(u_unreach, RTerm::Unreachable);
    cb.terminate(u_resume, RTerm::Throw(None));

    let caller = cb.finish();
    let caller_item = test_item("caller", interns);
    let caller_interns_ref = caller_item.jir.interns().unwrap().clone();
    let mut table = BTreeMap::new();
    table.insert(JsName::new("caller".to_owned()), caller_item);
    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::new("caller".to_owned()), Ok(caller.clone()));
    let live: BTreeSet<JsName> = table.keys().cloned().collect();

    caller
        .verify_carriers(
            &caller_interns_ref.types,
            crate::opt::observed_carriers(&caller),
        )
        .expect("pre-func caller must verify");
    let stats = run_checked(&table, &mut funcs, &live, &[]);
    assert_eq!(stats.modified, 1, "stats={stats:?}");
    assert_eq!(stats.witnesses_failed, 0);
    assert!(!funcs[&JsName::new("caller".to_owned())]
        .as_ref()
        .unwrap()
        .has_invoke());

    let sites = [InvokePrunedSite {
        block: FuncBuilder::ENTRY,
        reason: InvokePruneReason::NoopUnwindChain,
    }];
    witness::check_invoke_pruning(
        &caller,
        &caller_interns_ref,
        &sites,
        &table,
        &BTreeMap::from([(JsName::new("caller".to_owned()), Ok(caller.clone()))]),
        &live,
        &[],
    )
    .expect("witness must accept NoopUnwindChain with inner noop Invoke + Unreachable arm");
}

#[test]
fn unwind_chain_ending_only_in_unreachable_never_prunes() {
    let mut interns = Interns::new();
    let unit_ty = unit_types(&mut interns);
    let throwing_host = HostPayload::Marker {
        section: interns.intern_str("rcgjs.host.invoke"),
        def: DefinitionId {
            crate_id: 0,
            local_hash: 54,
        },
        helpers: Vec::new(),
    };
    let mut cb = FuncBuilder::new(
        item_id(301),
        Signature {
            arguments: Vec::new(),
            result: unit_ty,
            abi: AbiSignature::default(),
        },
    );
    let b_done = cb.block();
    let u_unreach = cb.block();
    cb.invoke_effect(
        FuncBuilder::ENTRY,
        OpKind::Host {
            payload: throwing_host,
            args: Vec::new(),
        },
        O,
        (b_done, Vec::new()),
        (u_unreach, Vec::new()),
    );
    cb.terminate(b_done, RTerm::Return(None));
    cb.terminate(u_unreach, RTerm::Unreachable);
    let caller = cb.finish();
    let caller_item = test_item("caller", interns);
    let caller_interns_ref = caller_item.jir.interns().unwrap().clone();
    let mut table = BTreeMap::new();
    table.insert(JsName::new("caller".to_owned()), caller_item);
    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::new("caller".to_owned()), Ok(caller.clone()));
    let live: BTreeSet<JsName> = table.keys().cloned().collect();

    let stats = run_checked(&table, &mut funcs, &live, &[]);
    assert_eq!(stats.modified, 0);
    assert!(funcs[&JsName::new("caller".to_owned())]
        .as_ref()
        .unwrap()
        .has_invoke());
    let forged = [InvokePrunedSite {
        block: FuncBuilder::ENTRY,
        reason: InvokePruneReason::NoopUnwindChain,
    }];
    assert!(witness::check_invoke_pruning(
        &caller,
        &caller_interns_ref,
        &forged,
        &table,
        &funcs,
        &live,
        &[],
    )
    .is_err());
}

#[test]
fn committed_fmt_kernel_invoke_prunes_while_uncommitted_standard_op_is_preserved() {
    use crate::jir::semantic::ConstTree;

    for committed in [true, false] {
        let mut drop_interns = Interns::new();
        let unit_d = unit_types(&mut drop_interns);
        let real_drop = build_non_empty_drop(&mut drop_interns, unit_d);

        let mut fmt_interns = Interns::new();
        let unit_f = unit_types(&mut fmt_interns);
        let host_throw = fmt_interns.intern_str("user_throw");
        let mut fb = FuncBuilder::new(
            item_id(302),
            Signature {
                arguments: vec![unit_f, unit_f],
                result: unit_f,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let _r = fb.param(unit_f, O);
        let _a = fb.param(unit_f, O);
        fb.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: Callee::Runtime {
                    member: host_throw,
                    sysroot: false,
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
            O,
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let fmt_write_fn = fb.finish();

        let mut interns = Interns::new();
        let unit_c = unit_types(&mut interns);
        let fmt_sym = interns.intern_str("string_write_fmt");
        let drop_sym = interns.intern_str("real_drop");
        let mut cb = FuncBuilder::new(
            item_id(303),
            Signature {
                arguments: vec![unit_c],
                result: unit_c,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let recv = cb.param(unit_c, O);
        let drop_cell = cb.cell(unit_c, false, O);
        cb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(drop_cell), O);
        let args_val = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            unit_c,
            O,
        );
        let b_done = cb.block();
        let b_unw = cb.block();
        cb.invoke_effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: Callee::Direct {
                    item: item_id(302),
                    link_name: fmt_sym,
                },
                function: None,
                args: vec![recv, args_val],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StringFmtWriteFmt),
                host: None,
            },
            O,
            (b_done, Vec::new()),
            (b_unw, Vec::new()),
        );
        cb.terminate(b_done, RTerm::Return(None));
        cb.effect(
            b_unw,
            OpKind::Drop {
                root: Root::Cell(drop_cell),
                path: Vec::new(),
                glue: DropGlue::Direct {
                    item: item_id(99),
                    link_name: drop_sym,
                },
            },
            O,
        );
        cb.terminate(b_unw, RTerm::Throw(None));
        let mut caller = cb.finish();
        if committed {
            caller.values[args_val].carrier = Carrier::HostString;
        }

        let caller_item = test_item("caller", interns);
        let caller_interns_ref = caller_item.jir.interns().unwrap().clone();
        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("real_drop".to_owned()),
            test_item("real_drop", drop_interns),
        );
        table.insert(
            JsName::new("string_write_fmt".to_owned()),
            test_item("string_write_fmt", fmt_interns),
        );
        table.insert(JsName::new("caller".to_owned()), caller_item);

        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("real_drop".to_owned()), Ok(real_drop));
        funcs.insert(JsName::new("string_write_fmt".to_owned()), Ok(fmt_write_fn));
        funcs.insert(JsName::new("caller".to_owned()), Ok(caller.clone()));
        let live: BTreeSet<JsName> = table.keys().cloned().collect();

        let pre_funcs = funcs.clone();
        caller
            .verify_carriers(
                &caller_interns_ref.types,
                crate::opt::observed_carriers(&caller),
            )
            .expect("pre-func caller must verify");
        let stats = run_checked(&table, &mut funcs, &live, &[]);
        if committed {
            assert_eq!(stats.modified, 1, "stats={stats:?}");
            assert_eq!(stats.witnesses_failed, 0);
            assert!(!funcs[&JsName::new("caller".to_owned())]
                .as_ref()
                .unwrap()
                .has_invoke());
        } else {
            assert_eq!(stats.modified, 0);
            assert!(funcs[&JsName::new("caller".to_owned())]
                .as_ref()
                .unwrap()
                .has_invoke());
            let forged = [InvokePrunedSite {
                block: FuncBuilder::ENTRY,
                reason: InvokePruneReason::ProtectedOpCannotThrow,
            }];
            assert!(witness::check_invoke_pruning(
                &caller,
                &caller_interns_ref,
                &forged,
                &table,
                &pre_funcs,
                &live,
                &[],
            )
            .is_err());
        }
    }
}

#[test]
fn prunes_non_throwing_nv_shims_and_deref_standard_noop_unwind_with_witness() {
    use crate::jir::semantic::StandardOperation;

    let mut noop_interns = Interns::new();
    let unit_noop = unit_types(&mut noop_interns);
    let mut noop_b = FuncBuilder::new(
        item_id(401),
        Signature {
            arguments: Vec::new(),
            result: unit_noop,
            abi: AbiSignature::default(),
        },
    );
    noop_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let noop_std_fn = noop_b.finish();

    // Callee 1: calls non-throwing sysroot runtime shim `__rt.nv_box_track_slot` -> must be
    // proved non-throwing.
    let mut nv_interns = Interns::new();
    let unit_nv = unit_types(&mut nv_interns);
    let nv_clear_sym = nv_interns.intern_str("nv_box_track_slot");
    let mut nv_b = FuncBuilder::new(
        item_id(402),
        Signature {
            arguments: Vec::new(),
            result: unit_nv,
            abi: AbiSignature::default(),
        },
    );
    nv_b.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: Callee::Runtime {
                member: nv_clear_sym,
                sysroot: true,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
    );
    nv_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let nv_clear_fn = nv_b.finish();

    // Callee 2: calls throwing sysroot runtime shim `__rt.bstr_utf8_bytes` -> may throw!
    let mut throw_interns = Interns::new();
    let unit_th = unit_types(&mut throw_interns);
    let nv_grow_sym = throw_interns.intern_str("bstr_utf8_bytes");
    let mut th_b = FuncBuilder::new(
        item_id(403),
        Signature {
            arguments: Vec::new(),
            result: unit_th,
            abi: AbiSignature::default(),
        },
    );
    th_b.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: Callee::Runtime {
                member: nv_grow_sym,
                sysroot: true,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
    );
    th_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let throwing_grow_fn = th_b.finish();

    // Caller:
    // b0: Invoke nv_clear_fn (non-throwing -> pruned with ProtectedOpCannotThrow!)
    // b1: Invoke throwing_grow_fn whose unwind block does Deref(ref_unit) + Standard noop call
    //     -> pruned with UnwindChainIsNoOp!
    let mut caller_interns = Interns::new();
    let unit_c = unit_types(&mut caller_interns);
    const REF_UNIT: TypeId = TypeId(2);
    caller_interns.intern_type(TypeDescriptor {
        id: REF_UNIT,
        name: None,
        kind: TypeKind::Reference {
            pointee: unit_c,
            mutable: false,
        },
        layout: LayoutFacts {
            size: Some(4),
            sized: true,
            ..LayoutFacts::default()
        },
        meta: TypeMeta::default(),
        js: JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: REF_UNIT,
            unsized_tail: None,
            enum_repr: None,
            is_primitive_enum: false,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    });
    let nv_sym = caller_interns.intern_str("nv_clear_fn");
    let grow_sym = caller_interns.intern_str("throwing_grow_fn");
    let noop_sym = caller_interns.intern_str("noop_std_fn");

    let mut cb = FuncBuilder::new(
        item_id(404),
        Signature {
            arguments: vec![REF_UNIT],
            result: unit_c,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let b0 = FuncBuilder::ENTRY;
    let b1 = cb.block();
    let b_done = cb.block();
    let b_unw_real = cb.block();
    let b_unw_noop = cb.block();
    let p_ref = cb.param(REF_UNIT, O);
    cb.invoke_effect(
        b0,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(402),
                link_name: nv_sym,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
        (b1, Vec::new()),
        (b_unw_real, Vec::new()),
    );
    cb.invoke_effect(
        b1,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(403),
                link_name: grow_sym,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
        (b_done, Vec::new()),
        (b_unw_noop, Vec::new()),
    );
    cb.terminate(b_done, RTerm::Return(None));

    // b_unw_real has a real throwing side effect (so b0 can ONLY prune because nv_clear_fn cannot throw).
    cb.effect(
        b_unw_real,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(403),
                link_name: grow_sym,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
    );
    cb.terminate(b_unw_real, RTerm::Throw(None));

    // b_unw_noop has Deref(p_ref) + CallSemantic::Standard(BTreeMapDrop) to empty noop_std_fn + Throw(None).
    let _d = cb.op(b_unw_noop, OpKind::Deref(p_ref), unit_c, O);
    cb.effect(
        b_unw_noop,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(401),
                link_name: noop_sym,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::BTreeMapDrop),
            host: None,
        },
        O,
    );
    cb.terminate(b_unw_noop, RTerm::Throw(None));

    let caller = cb.finish();
    let caller_item = test_item("caller", caller_interns);
    let caller_interns_ref = caller_item.jir.interns().unwrap().clone();

    let mut table = BTreeMap::new();
    table.insert(
        JsName::new("noop_std_fn".to_owned()),
        test_item("noop_std_fn", noop_interns),
    );
    table.insert(
        JsName::new("nv_clear_fn".to_owned()),
        test_item("nv_clear_fn", nv_interns),
    );
    table.insert(
        JsName::new("throwing_grow_fn".to_owned()),
        test_item("throwing_grow_fn", throw_interns),
    );
    table.insert(JsName::new("caller".to_owned()), caller_item);

    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::new("noop_std_fn".to_owned()), Ok(noop_std_fn));
    funcs.insert(JsName::new("nv_clear_fn".to_owned()), Ok(nv_clear_fn));
    funcs.insert(
        JsName::new("throwing_grow_fn".to_owned()),
        Ok(throwing_grow_fn),
    );
    funcs.insert(JsName::new("caller".to_owned()), Ok(caller.clone()));
    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let pre_funcs = funcs.clone();

    let stats = run_checked(&table, &mut funcs, &live, &[]);
    assert_eq!(stats.modified, 1);
    assert_eq!(stats.witnesses_failed, 0);
    assert!(
        !funcs[&JsName::new("caller".to_owned())]
            .as_ref()
            .unwrap()
            .has_invoke(),
        "both nv_clear non-throwing invoke and Deref+Standard-noop unwind invoke must prune"
    );

    // Negative witness check: claiming throwing_grow_fn cannot throw must fail verification!
    let forged = [InvokePrunedSite {
        block: b1,
        reason: InvokePruneReason::ProtectedOpCannotThrow,
    }];
    assert!(
        witness::check_invoke_pruning(
            &caller,
            &caller_interns_ref,
            &forged,
            &table,
            &pre_funcs,
            &live,
            &[],
        )
        .is_err(),
        "witness must reject claiming nv_grow_one_arr cannot throw"
    );
}

#[test]
fn translation_validation_prune_invoke_preserves_normal_and_unwind_semantics() {
    let mut interns = Interns::new();
    let unit = unit_types(&mut interns);
    let safe_str = interns.intern_str("safe_callee");
    let throw_str = interns.intern_str("may_throw_callee");
    let noop_drop_str = interns.intern_str("empty_drop");

    let unit_sig = Signature {
        arguments: Vec::new(),
        result: unit,
        abi: AbiSignature::default(),
    };

    // 1. Safe callee: simply returns ().
    let mut sb = FuncBuilder::new(item_id(10), unit_sig.clone());
    sb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let safe_func = sb.finish();

    // 2. Empty drop glue: simply returns ().
    let mut db = FuncBuilder::new(item_id(11), unit_sig.clone());
    db.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let empty_drop_func = db.finish();

    // 3. Throwing callee: directly throws (`RTerm::Throw(None)`).
    let mut tb = FuncBuilder::new(item_id(12), unit_sig.clone());
    tb.terminate(FuncBuilder::ENTRY, RTerm::Throw(None));
    let throwing_func = tb.finish();

    // Caller A: invokes `safe_callee` with an unwind landing pad -> pruned by ProtectedOpCannotThrow.
    let mut ca = FuncBuilder::new(item_id(13), unit_sig.clone());
    let a0 = FuncBuilder::ENTRY;
    let a_norm = ca.block();
    let a_unw = ca.block();
    ca.invoke_effect(
        a0,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(10),
                link_name: safe_str,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
        (a_norm, Vec::new()),
        (a_unw, Vec::new()),
    );
    ca.terminate(a_norm, RTerm::Return(None));
    ca.terminate(a_unw, RTerm::Throw(None));
    let caller_a_before = ca.finish();

    // Caller B: invokes `may_throw_callee` with a no-op unwind chain (Drop(None) -> Throw(None))
    // -> pruned by NoopUnwindChain, preserving the unwind trap identically!
    let mut cb = FuncBuilder::new(item_id(14), unit_sig);
    let b0 = FuncBuilder::ENTRY;
    let b_norm = cb.block();
    let b_unw = cb.block();
    cb.invoke_effect(
        b0,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(12),
                link_name: throw_str,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
        (b_norm, Vec::new()),
        (b_unw, Vec::new()),
    );
    cb.terminate(b_norm, RTerm::Return(None));
    cb.effect(
        b_unw,
        OpKind::Call {
            callee: Callee::Direct {
                item: item_id(11),
                link_name: noop_drop_str,
            },
            function: None,
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
        },
        O,
    );
    cb.terminate(b_unw, RTerm::Throw(None));
    let caller_b_before = cb.finish();

    let mut table = BTreeMap::new();
    for name in [
        "safe_callee",
        "empty_drop",
        "may_throw_callee",
        "caller_a",
        "caller_b",
    ] {
        table.insert(
            JsName::new(name.to_owned()),
            test_item(name, interns.clone()),
        );
    }
    let live: BTreeSet<JsName> = table.keys().cloned().collect();
    let mut funcs = BTreeMap::from([
        (JsName::new("safe_callee".to_owned()), Ok(safe_func.clone())),
        (
            JsName::new("empty_drop".to_owned()),
            Ok(empty_drop_func.clone()),
        ),
        (
            JsName::new("may_throw_callee".to_owned()),
            Ok(throwing_func.clone()),
        ),
        (
            JsName::new("caller_a".to_owned()),
            Ok(caller_a_before.clone()),
        ),
        (
            JsName::new("caller_b".to_owned()),
            Ok(caller_b_before.clone()),
        ),
    ]);

    let stats = run_checked(&table, &mut funcs, &live, &[]);
    assert_eq!(stats.modified, 2);
    assert_eq!(stats.witnesses_failed, 0);

    let caller_a_after = funcs[&JsName::new("caller_a".to_owned())]
        .as_ref()
        .unwrap()
        .clone();
    let caller_b_after = funcs[&JsName::new("caller_b".to_owned())]
        .as_ref()
        .unwrap()
        .clone();
    assert!(!caller_a_after.has_invoke());
    assert!(!caller_b_after.has_invoke());

    let callees = BTreeMap::from([
        (safe_str, &safe_func),
        (noop_drop_str, &empty_drop_func),
        (throw_str, &throwing_func),
    ]);
    let hook = |_: &rcgjs_object::jir::semantic::DirectItemRef, _: Vec<rcgjs_interp::Value>| {
        Err(rcgjs_interp::Trap::Hook("unexpected".to_owned()))
    };
    let hooks = rcgjs_interp::Hooks::new(&hook);
    let cases: Vec<rcgjs_interp::InputCase> = vec![Box::new(|_| Vec::new())];

    rcgjs_interp::compare_funcs_with_callees(
        &caller_a_before,
        &caller_a_after,
        &interns.types,
        &interns,
        &hooks,
        Some(&callees),
        Some(&callees),
        false,
        &cases,
    )
    .expect("pruning non-throwing invoke must preserve semantics");

    // For caller_b, `empty_drop` was an empty call inside the pruned noop unwind chain; ignoring
    // resolved calls lets us verify the exact Trap::Unwind outcome & trace match!
    rcgjs_interp::compare_funcs_with_callees(
        &caller_b_before,
        &caller_b_after,
        &interns.types,
        &interns,
        &hooks,
        Some(&callees),
        Some(&callees),
        true,
        &cases,
    )
    .expect("pruning noop unwind chain must preserve unwind outcome");
}
