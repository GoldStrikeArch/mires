use std::collections::BTreeSet;

use super::f64_display::count_value_uses;
use super::*;

fn make_generated_link_item(
    name: crate::item::JsName,
    kind: crate::item::ItemKind,
    refs: BTreeSet<crate::item::JsName>,
    debug_path: &str,
) -> crate::item::LinkItem {
    crate::item::LinkItem {
        name,
        kind,
        js: String::new(),
        refs,
        zombies: Vec::new(),
        linkage: crate::item::Linkage::internal(),
        debug_path: debug_path.to_owned(),
        crate_name: "generated".to_owned(),
        synthesized: None,
        map: crate::item::ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "unit test builds PanicInfo/panic_fmt/rust_begin_unwind whole-program JIR fixture inline"
)]
fn post_dce_strips_dead_panic_info_location_and_loc_params_and_preserves_when_read() {
    use crate::item::ItemKind;
    use crate::lower::js::host::{ItemEntry, ItemIndex};
    use crate::opts::Opts;
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, PreAbi, RCallee, RTerm, Root};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId, SourceFact};
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, ConstTree, DefinitionId, ItemId, Signature,
    };
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, PointerForm, StructMeta, TypeDescriptor, TypeId, TypeKind, WellKnownAdt,
    };
    use std::collections::BTreeMap;
    use std::sync::Arc;

    const O: OriginId = OriginId(0);
    let run_case = |unwind_reads_location: bool| {
        let mut interns = Interns::new();
        let file_id = interns.intern_str("/Users/secret-host/src/main.rs");
        let fact_id = interns.intern_source_fact(SourceFact {
            file: file_id,
            line: 7,
            col: 3,
        });
        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let loc_ty = TypeId(3);
        let ref_loc = TypeId(4);
        let pi_ty = TypeId(5);
        let ref_pi = TypeId(6);

        let mk_js = |id: TypeId, is_indirect: bool| JsFacts {
            is_indirect,
            ..JsFacts::plain(id)
        };
        interns.types.insert(TypeDescriptor {
            id: unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
            js: mk_js(unit, false),
        });
        interns.types.insert(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: mk_js(bool_ty, false),
        });
        let loc_short = interns.intern_str("Location");
        interns.types.insert(TypeDescriptor {
            id: loc_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: loc_short,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
            js: mk_js(loc_ty, true),
        });
        let mut ref_loc_js = mk_js(ref_loc, false);
        ref_loc_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(TypeDescriptor {
            id: ref_loc,
            name: None,
            kind: TypeKind::Reference {
                pointee: loc_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: ref_loc_js,
        });
        let pi_short = interns.intern_str("PanicInfo");
        let k_msg = FieldKey::Name(interns.intern_str("message"));
        let k_loc = FieldKey::Name(interns.intern_str("location"));
        let k_unwind = FieldKey::Name(interns.intern_str("can_unwind"));
        let k_no_bt = FieldKey::Name(interns.intern_str("force_no_backtrace"));
        interns.types.insert(TypeDescriptor {
            id: pi_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 2,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: pi_short,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: k_msg,
                            ty: unit,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: k_loc,
                            ty: ref_loc,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: k_unwind,
                            ty: bool_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: k_no_bt,
                            ty: bool_ty,
                            offset: 5,
                        },
                    ]),
                    meta: StructMeta {
                        well_known: Some(WellKnownAdt::PanicInfo),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: mk_js(pi_ty, true),
        });
        let mut ref_pi_js = mk_js(ref_pi, false);
        ref_pi_js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(TypeDescriptor {
            id: ref_pi,
            name: None,
            kind: TypeKind::Reference {
                pointee: pi_ty,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: ref_pi_js,
        });

        let unwind_sym = interns.intern_str("rust_begin_unwind");
        let panic_fmt_sym = interns.intern_str("core$panicking$panic_fmt");
        let caller_loc_sym = interns.intern_str("caller_location");

        let unwind_item = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 10,
            },
            instantiation: 0,
        };
        let panic_fmt_item = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 11,
            },
            instantiation: 0,
        };
        let caller_item = ItemId {
            definition: DefinitionId {
                crate_id: 3,
                local_hash: 12,
            },
            instantiation: 0,
        };

        // `rust_begin_unwind(info: &PanicInfo)`
        let mut b_u = FuncBuilder::new(
            unwind_item,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![ref_pi],
                result: unit,
            },
        );
        let eu = FuncBuilder::ENTRY;
        let p_info = b_u.param(ref_pi, O);
        let d_info = b_u.op(eu, OpKind::Deref(p_info), pi_ty, O);
        if unwind_reads_location {
            let _loc = b_u.op(
                eu,
                OpKind::Field {
                    base: d_info,
                    variant: None,
                    field: 1,
                },
                ref_loc,
                O,
            );
        } else {
            let _cw = b_u.op(
                eu,
                OpKind::Field {
                    base: d_info,
                    variant: None,
                    field: 2,
                },
                bool_ty,
                O,
            );
        }
        b_u.terminate(eu, RTerm::Return(None));
        let f_u = b_u
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("f_u verifies")
            .into_abi_rewritten_unchanged();

        // `panic_fmt($loc)` -> packs `PanicInfo { location: caller_location(), can_unwind: true }`
        let mut b_pf = FuncBuilder::new(
            panic_fmt_item,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    caller_location: true,
                    ..AbiSignature::default()
                },
                arguments: Vec::new(),
                result: unit,
            },
        );
        let ep = FuncBuilder::ENTRY;
        let _loc_param = b_pf.param(ref_loc, O);
        let loc_v = b_pf.op(
            ep,
            OpKind::Intrinsic {
                name: caller_loc_sym,
                types: Vec::new(),
                fallback: None,
                args: Vec::new(),
                track_caller: CallerLocation::Forward,
            },
            ref_loc,
            O,
        );
        let msg = b_pf.op(
            ep,
            OpKind::Aggregate {
                ty: unit,
                variant: 0,
                fields: Vec::new(),
                active_field: None,
            },
            unit,
            O,
        );
        let cw = b_pf.op(
            ep,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        let no_bt = b_pf.op(
            ep,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        let pi = b_pf.op(
            ep,
            OpKind::Aggregate {
                ty: pi_ty,
                variant: 0,
                fields: vec![msg, loc_v, cw, no_bt],
                active_field: None,
            },
            pi_ty,
            O,
        );
        let cell = b_pf.cell(pi_ty, false, O);
        b_pf.effect(ep, OpKind::CellAlloc(cell), O);
        b_pf.effect(ep, OpKind::CellStore { cell, v: pi }, O);
        let pi_ref = b_pf.op(
            ep,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            ref_pi,
            O,
        );
        let _c = b_pf.op(
            ep,
            OpKind::Call {
                callee: RCallee::Foreign {
                    definition: unwind_item.definition,
                    symbol: unwind_sym,
                },
                semantic: CallSemantic::Ordinary,
                args: vec![pi_ref],
                track_caller: CallerLocation::NotTracked,
            },
            unit,
            O,
        );
        b_pf.terminate(ep, RTerm::Return(None));
        let f_pf = b_pf
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("f_pf verifies")
            .into_abi_rewritten_unchanged();

        // `caller()` calls `panic_fmt()` with `CallerLocation::Site(fact_id)`
        let mut b_c = FuncBuilder::new(
            caller_item,
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: unit,
            },
        );
        let ec = FuncBuilder::ENTRY;
        let _call_pf = b_c.op(
            ec,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: panic_fmt_item,
                    link_name: panic_fmt_sym,
                },
                semantic: CallSemantic::Ordinary,
                args: Vec::new(),
                track_caller: CallerLocation::Site(fact_id),
            },
            unit,
            O,
        );
        b_c.terminate(ec, RTerm::Return(None));
        let f_c = b_c
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("f_c verifies")
            .into_abi_rewritten_unchanged();

        let shared_interns = Arc::new(interns);
        let mk_item = |name: &str, crate_name: &str| {
            let mut it = make_generated_link_item(
                JsName::new(name.to_owned()),
                ItemKind::Fn,
                BTreeSet::new(),
                name,
            );
            it.crate_name = crate_name.to_owned();
            it.jir = crate::item::LinkJir::from_summary_with_interns(
                ItemSummary::synthetic_available(JsName::from(name), None),
                Arc::clone(&shared_interns),
            );
            it
        };

        let n_u = JsName::new("rust_begin_unwind".to_owned());
        let n_pf = JsName::new("core$panicking$panic_fmt".to_owned());
        let n_pf_h2b = JsName::new("core$panicking$panic_fmt$h2b".to_owned());
        let n_c = JsName::new("caller".to_owned());
        let mut table = BTreeMap::new();
        table.insert(n_u.clone(), mk_item("rust_begin_unwind", "std"));
        table.insert(n_pf.clone(), mk_item("core$panicking$panic_fmt", "core"));
        table.insert(
            n_pf_h2b.clone(),
            mk_item("core$panicking$panic_fmt$h2b", "core"),
        );
        table.insert(n_c.clone(), mk_item("caller", "app"));
        let live = BTreeSet::from([n_u.clone(), n_pf.clone(), n_pf_h2b.clone(), n_c.clone()]);
        let mut funcs = BTreeMap::from([
            (n_u, Ok(f_u)),
            (n_pf.clone(), Ok(f_pf)),
            (n_c.clone(), Ok(f_c)),
        ]);
        let mut items = ItemIndex::new();
        items.insert(
            panic_fmt_item,
            ItemEntry {
                name: n_pf.as_str().to_owned(),
                params: Some(1),
                result: Some(unit),
                arguments: Vec::new(),
                caller_location: true,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let mut repr = ReprOutcome::default();
        repr.bodies.insert(
            n_pf_h2b.clone(),
            crate::plan::native_types::NativeBody {
                parameters: vec!["$loc".to_owned()],
                statements: vec![mires_jsast::jsast::Stmt::Return(Some(
                    mires_jsast::jsast::call(
                        mires_jsast::jsast::Expr::Ident(n_pf.as_str().to_owned()),
                        vec![mires_jsast::jsast::Expr::Ident("$loc".to_owned())],
                    ),
                ))],
            },
        );
        let opts = Opts::default().with_optimized();

        let mut host_part = crate::link::compile::fat_region::ActiveHostRegionInstalled::default();
        host_part
            .host_call_retargets
            .insert(panic_fmt_item, n_pf_h2b.clone());
        let str_region = InstalledStrRegion::HostUtf16Partition(Box::new(host_part));
        let out = optimize_whole_program_post_dce(
            &mut funcs,
            PostDceInput {
                table: &table,
                live: &live,
                items: &items,
                repr: &repr,
                str_region: &str_region,
                opts: &opts,
                can_use_native_string: &|_| false,
                pinned_loc_items: None,
            },
        );
        (out, funcs, panic_fmt_item, n_pf, n_pf_h2b, n_c)
    };

    // 1. `rust_begin_unwind` does NOT read `.location` -> stripped completely (including `$h2b` adapter)!
    let (out_min, funcs_min, pf_id, n_pf, n_pf_h2b, n_c) = run_case(false);
    assert!(out_min.stripped_panic_info_location);
    assert!(out_min.stripped_loc_items.contains(&pf_id));
    let updated = out_min.updated_items.expect("updated ItemIndex");
    assert!(!updated[&pf_id].caller_location);
    assert_eq!(updated[&pf_id].params, Some(0));
    let updated_bodies = out_min
        .updated_repr_bodies
        .expect("updated $h2b adapter bodies");
    let stripped_adapter = &updated_bodies[&n_pf_h2b];
    assert!(
        stripped_adapter.parameters.is_empty(),
        "transparent $h2b adapter must drop trailing $loc param"
    );
    let pf_fn = funcs_min[&n_pf].as_ref().expect("pf ok");
    assert!(!pf_fn.sig.abi.caller_location);
    assert!(pf_fn.params().is_empty());
    let caller_fn = funcs_min[&n_c].as_ref().expect("caller ok");
    assert!(caller_fn.blocks[mires_jir_ssa::repr::RBlockId(0)]
        .plain_ops
        .iter()
        .any(|op| matches!(
            op.kind,
            OpKind::Call {
                track_caller: CallerLocation::NotTracked,
                ..
            }
        )));

    // 2. `rust_begin_unwind` DOES read `.location` -> preserved untouched!
    let (out_full, funcs_full, pf_id_full, n_pf_full, _, _) = run_case(true);
    assert!(!out_full.stripped_panic_info_location);
    assert!(!out_full.stripped_loc_items.contains(&pf_id_full));
    assert!(out_full.updated_items.is_none());
    assert!(out_full.updated_repr_bodies.is_none());
    let pf_full = funcs_full[&n_pf_full].as_ref().expect("pf full ok");
    assert!(pf_full.sig.abi.caller_location);
    assert_eq!(pf_full.params().len(), 1);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "unit test builds TwoWaySearcher::new and reader whole-program JIR fixture inline"
)]
fn post_dce_simplifies_two_way_searcher_new_only_when_algo_fields_unread() {
    use crate::item::ItemKind;
    use crate::lower::js::host::ItemIndex;
    use crate::opts::Opts;
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, PreAbi, RTerm};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ConstTree, DefinitionId, ItemId, Signature};
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
        NominalAbi, PinnedBoundary, PointerForm, StructMeta, TypeDescriptor, TypeId, TypeKind,
        WellKnownAdt,
    };
    use std::collections::BTreeMap;
    use std::sync::Arc;

    const O: OriginId = OriginId(0);
    let run_case = |reader_reads_crit_pos: bool| {
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let slice_u8 = TypeId(2);
        let ref_slice_u8 = TypeId(3);
        let usize_ty = TypeId(4);
        let u64_ty = TypeId(5);
        let tw_ty = TypeId(6);

        let mk_js = |id: TypeId, is_indirect: bool| JsFacts {
            is_indirect,
            ..JsFacts::plain(id)
        };
        let mk_int = |id: TypeId, width: IntWidth, size: u64| {
            let mut js = mk_js(id, false);
            js.shape = JsShape::Int(IntFacts {
                signed: false,
                width,
            });
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Integer {
                    signed: false,
                    width,
                },
                layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size).unwrap()),
                js,
            }
        };
        interns.types.insert(mk_int(u8_ty, IntWidth::W8, 1));
        interns.types.insert(TypeDescriptor {
            id: slice_u8,
            name: None,
            kind: TypeKind::Slice(u8_ty),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: mk_js(slice_u8, true),
        });
        let mut r_slice_js = mk_js(ref_slice_u8, false);
        r_slice_js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.types.insert(TypeDescriptor {
            id: ref_slice_u8,
            name: None,
            kind: TypeKind::Reference {
                pointee: slice_u8,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: r_slice_js,
        });
        interns.types.insert(mk_int(usize_ty, IntWidth::W32, 4));
        interns.types.insert(mk_int(u64_ty, IntWidth::W64, 8));

        let tw_short = interns.intern_str("TwoWaySearcher");
        let field_specs: &[(&str, TypeId)] = &[
            ("crit_pos", usize_ty),
            ("crit_pos_back", usize_ty),
            ("period", usize_ty),
            ("byteset", u64_ty),
            ("position", usize_ty),
            ("end", usize_ty),
            ("memory", usize_ty),
            ("memory_back", usize_ty),
        ];
        let fields: IndexVec<_, FieldDescriptor> = IndexVec::from(
            field_specs
                .iter()
                .enumerate()
                .map(|(i, &(fname, fty))| FieldDescriptor {
                    key: FieldKey::Name(interns.intern_str(fname)),
                    ty: fty,
                    offset: (i * 8) as u64,
                })
                .collect::<Vec<_>>(),
        );
        interns.types.insert(TypeDescriptor {
            id: tw_ty,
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
                    name: tw_short,
                    fields,
                    meta: StructMeta {
                        well_known: Some(WellKnownAdt::TwoWaySearcher),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(64, std::num::NonZeroU64::new(8).unwrap()),
            js: mk_js(tw_ty, true),
        });

        let ctor_item = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 51,
            },
            instantiation: 0,
        };
        let reader_item = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 52,
            },
            instantiation: 0,
        };

        // Multi-block `TwoWaySearcher::new` with a dummy second block.
        let mut b_ctor = FuncBuilder::new(
            ctor_item,
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![ref_slice_u8, usize_ty],
                result: tw_ty,
            },
        );
        let ec = FuncBuilder::ENTRY;
        let _needle = b_ctor.param(ref_slice_u8, O);
        let end_p = b_ctor.param(usize_ty, O);
        let b_next = b_ctor.block();
        b_ctor.terminate(
            ec,
            RTerm::Goto(mires_jir_ssa::repr::BlockTarget::bare(b_next)),
        );
        let c1 = b_ctor.op(
            b_next,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            usize_ty,
            O,
        );
        let c1_64 = b_ctor.op(
            b_next,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W64,
            }),
            u64_ty,
            O,
        );
        let agg = b_ctor.op(
            b_next,
            OpKind::Aggregate {
                ty: tw_ty,
                variant: 0,
                fields: vec![c1, c1, c1, c1_64, c1, end_p, c1, c1],
                active_field: None,
            },
            tw_ty,
            O,
        );
        b_ctor.terminate(b_next, RTerm::Return(Some(agg)));
        let f_ctor = b_ctor
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("ctor verifies")
            .into_abi_rewritten_unchanged();

        // Reader either reads `position` (field 4) or `crit_pos` (field 0).
        let mut b_rd = FuncBuilder::new(
            reader_item,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![tw_ty],
                result: usize_ty,
            },
        );
        let er = FuncBuilder::ENTRY;
        let tw_p = b_rd.param(tw_ty, O);
        let f_val = b_rd.op(
            er,
            OpKind::Field {
                base: tw_p,
                variant: None,
                field: if reader_reads_crit_pos { 0 } else { 4 },
            },
            usize_ty,
            O,
        );
        b_rd.terminate(er, RTerm::Return(Some(f_val)));
        let f_rd = b_rd
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("reader verifies")
            .into_abi_rewritten_unchanged();

        let shared_interns = Arc::new(interns);
        let mk_item = |name: &str, debug_path: &str| {
            let mut it = make_generated_link_item(
                JsName::new(name.to_owned()),
                ItemKind::Fn,
                BTreeSet::new(),
                debug_path,
            );
            it.crate_name = "core".to_owned();
            it.jir = crate::item::LinkJir::from_summary_with_interns(
                ItemSummary::synthetic_available(JsName::from(name), None),
                Arc::clone(&shared_interns),
            );
            it
        };

        let n_ctor = JsName::new("core$str$pattern$TwoWaySearcher$new".to_owned());
        let n_rd = JsName::new("core$str$pattern$reader".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            n_ctor.clone(),
            mk_item(n_ctor.as_str(), "core::str::pattern::TwoWaySearcher::new"),
        );
        table.insert(
            n_rd.clone(),
            mk_item(n_rd.as_str(), "core::str::pattern::reader"),
        );
        let live = BTreeSet::from([n_ctor.clone(), n_rd.clone()]);
        let mut funcs = BTreeMap::from([(n_ctor.clone(), Ok(f_ctor)), (n_rd, Ok(f_rd))]);
        let mut items = ItemIndex::new();
        items.insert(
            ctor_item,
            crate::lower::js::host::ItemEntry {
                name: n_ctor.as_str().to_owned(),
                params: Some(2),
                result: Some(tw_ty),
                arguments: vec![ref_slice_u8, usize_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let repr = ReprOutcome::default();
        let opts = Opts::default().with_optimized();

        let str_region = InstalledStrRegion::UniformBytes;
        let _ = optimize_whole_program_post_dce(
            &mut funcs,
            PostDceInput {
                table: &table,
                live: &live,
                items: &items,
                repr: &repr,
                str_region: &str_region,
                opts: &opts,
                can_use_native_string: &|_| false,
                pinned_loc_items: None,
            },
        );
        funcs
            .remove(&n_ctor)
            .expect("ctor present")
            .expect("ctor ok")
    };

    // Positive: `crit_pos`/`crit_pos_back`/`period`/`byteset` unread -> 1-block ctor.
    let simplified = run_case(false);
    assert_eq!(
        simplified.blocks.len(),
        1,
        "TwoWaySearcher::new must simplify to 1 block when algo fields are unread"
    );

    // Negative: `crit_pos` read -> 2-block original body preserved!
    let preserved = run_case(true);
    assert_eq!(
        preserved.blocks.len(),
        2,
        "TwoWaySearcher::new must NOT simplify when crit_pos is read"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "unit test builds multi-caller whole-program JIR fixture for uniform constant arg propagation"
)]
fn post_dce_propagates_uniform_const_scalar_params_only_when_all_callers_agree() {
    use crate::item::ItemKind;
    use crate::lower::js::host::{ItemEntry, ItemIndex};
    use crate::opts::Opts;
    use mires_jir_ssa::repr::{
        BlockTarget, FuncBuilder, OpKind, PreAbi, RCallee, RTerm, SwitchCase,
    };
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, ConstTree, DefinitionId, ItemId, Signature,
    };
    use mires_object::jir::types::{
        IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, TypeDescriptor, TypeId, TypeKind,
    };
    use std::collections::BTreeMap;
    use std::sync::Arc;

    const O: OriginId = OriginId(0);
    let run_case = |second_call_flag: u128| {
        let mut interns = Interns::new();
        let bool_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let mk_js = |id: TypeId, int: Option<IntFacts>| JsFacts {
            shape: int.map_or(JsShape::Plain, JsShape::Int),
            ..JsFacts::plain(id)
        };
        interns.types.insert(TypeDescriptor {
            id: bool_ty,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: mk_js(bool_ty, None),
        });
        interns.types.insert(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: mk_js(
                u32_ty,
                Some(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
            ),
        });

        let callee_sym = interns.intern_str("helper_pad");
        let callee_item = ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: 81,
            },
            instantiation: 0,
        };
        let caller_item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 82,
            },
            instantiation: 0,
        };

        // `helper_pad(is_f32: bool) -> u32`: returns 11 if false, 99 if true.
        let mut b_cal = FuncBuilder::new(
            callee_item,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![bool_ty],
                result: u32_ty,
            },
        );
        let e = FuncBuilder::ENTRY;
        let flag = b_cal.param(bool_ty, O);
        let b_false = b_cal.block();
        let b_true = b_cal.block();
        b_cal.terminate(
            e,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase::bare(0, b_false)],
                default: BlockTarget::bare(b_true),
            },
        );
        let c11 = b_cal.op(
            b_false,
            OpKind::Const(ConstTree::Scalar {
                bits: 11,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        b_cal.terminate(b_false, RTerm::Return(Some(c11)));
        let c99 = b_cal.op(
            b_true,
            OpKind::Const(ConstTree::Scalar {
                bits: 99,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        b_cal.terminate(b_true, RTerm::Return(Some(c99)));
        let f_cal = b_cal
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("callee verifies")
            .into_abi_rewritten_unchanged();

        // Caller invokes `helper_pad(false)` and `helper_pad(second_call_flag != 0)`.
        let mut b_c = FuncBuilder::new(
            caller_item,
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: u32_ty,
            },
        );
        let ec = FuncBuilder::ENTRY;
        let arg0 = b_c.op(
            ec,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        let _r0 = b_c.op(
            ec,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_item,
                    link_name: callee_sym,
                },
                semantic: CallSemantic::Ordinary,
                args: vec![arg0],
                track_caller: CallerLocation::NotTracked,
            },
            u32_ty,
            O,
        );
        let arg1 = b_c.op(
            ec,
            OpKind::Const(ConstTree::Scalar {
                bits: second_call_flag,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        let r1 = b_c.op(
            ec,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_item,
                    link_name: callee_sym,
                },
                semantic: CallSemantic::Ordinary,
                args: vec![arg1],
                track_caller: CallerLocation::NotTracked,
            },
            u32_ty,
            O,
        );
        b_c.terminate(ec, RTerm::Return(Some(r1)));
        let f_c = b_c
            .finish()
            .into_verified::<PreAbi>(&interns.types)
            .expect("caller verifies")
            .into_abi_rewritten_unchanged();

        let shared_interns = Arc::new(interns);
        let mk_item = |name: &str, crate_name: &str| {
            let mut it = make_generated_link_item(
                JsName::new(name.to_owned()),
                ItemKind::Fn,
                BTreeSet::new(),
                name,
            );
            it.crate_name = crate_name.to_owned();
            it.jir = crate::item::LinkJir::from_summary_with_interns(
                ItemSummary::synthetic_available(JsName::from(name), None),
                Arc::clone(&shared_interns),
            );
            it
        };
        let n_cal = JsName::new("helper_pad".to_owned());
        let n_c = JsName::new("caller".to_owned());
        let mut table = BTreeMap::new();
        table.insert(n_cal.clone(), mk_item("helper_pad", "core"));
        table.insert(n_c.clone(), mk_item("caller", "app"));
        let live = BTreeSet::from([n_cal.clone(), n_c.clone()]);
        let mut funcs = BTreeMap::from([(n_cal.clone(), Ok(f_cal)), (n_c, Ok(f_c))]);
        let mut items = ItemIndex::new();
        items.insert(
            callee_item,
            ItemEntry {
                name: n_cal.as_str().to_owned(),
                params: Some(1),
                result: Some(u32_ty),
                arguments: vec![bool_ty],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: None,
            },
        );
        let repr = ReprOutcome::default();
        let opts = Opts::default().with_optimized();
        let str_region = InstalledStrRegion::UniformBytes;
        let _ = optimize_whole_program_post_dce(
            &mut funcs,
            PostDceInput {
                table: &table,
                live: &live,
                items: &items,
                repr: &repr,
                str_region: &str_region,
                opts: &opts,
                can_use_native_string: &|_| false,
                pinned_loc_items: None,
            },
        );
        funcs
            .remove(&n_cal)
            .expect("callee present")
            .expect("callee ok")
    };

    // Positive: both callers pass `false` -> `flag` constant-propagated, `99` branch pruned.
    let folded = run_case(0);
    assert!(
        !folded.blocks.iter().any(|b| b.plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 99,
                    width: IntWidth::W32,
                })
            )
        })),
        "uniform false param must fold switch and prune the `99` branch"
    );

    // Negative: callers pass `false` and `true` -> both branches preserved.
    let kept = run_case(1);
    assert!(
        kept.blocks.iter().any(|b| b.plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 99,
                    width: IntWidth::W32,
                })
            )
        })),
        "mixed false/true callers must NOT fold the param"
    );
}

#[derive(Clone, Copy)]
enum TransparentScalarMutCase {
    UnmutatedCopy,
    MutatedCopy,
    MutatedSourceBeforeCopy,
    CalleeMutatesParam,
}

fn make_transparent_options_interns() -> (
    mires_object::jir::interns::Interns,
    mires_object::jir::types::TypeId,
    mires_object::jir::types::TypeId,
) {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::DefinitionId;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldIdx, FieldKey, IntFacts, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, StructMeta, TransparentField, TypeDescriptor,
        TypeId, TypeKind,
    };

    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let options_ty = TypeId(2);
    let u32_int = IntFacts {
        signed: false,
        width: IntWidth::W32,
    };
    interns.types.insert(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Int(u32_int),
            ..JsFacts::plain(u32_ty)
        },
    });
    let options_name = interns.intern_str("Options");
    let field0 = FieldDescriptor {
        key: FieldKey::Transparent,
        ty: u32_ty,
        offset: 0,
    };
    interns.types.insert(TypeDescriptor {
        id: options_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 90,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: options_name,
                fields: IndexVec::from(vec![field0]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: u32_ty,
            }),
            shape: JsShape::Int(u32_int),
            ..JsFacts::plain(u32_ty)
        },
    });
    (interns, u32_ty, options_ty)
}

fn build_transparent_options_callee(
    interns: &mires_object::jir::interns::Interns,
    callee_item: mires_object::jir::semantic::ItemId,
    u32_ty: mires_object::jir::types::TypeId,
    options_ty: mires_object::jir::types::TypeId,
    case: TransparentScalarMutCase,
) -> mires_jir_ssa::repr::VerifiedFunc<mires_jir_ssa::repr::AbiRewritten> {
    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, OpKind, PreAbi, RTerm, SwitchCase};
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, ConstTree, Signature};
    use mires_object::jir::types::IntWidth;

    const O: OriginId = OriginId(0);
    let mut b_cal = FuncBuilder::new(
        callee_item,
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![options_ty],
            result: u32_ty,
        },
    );
    let e = FuncBuilder::ENTRY;
    let param_opts = b_cal.param(options_ty, O);
    if matches!(case, TransparentScalarMutCase::CalleeMutatesParam) {
        let two = b_cal.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        b_cal.effect(
            e,
            OpKind::SetField {
                base: param_opts,
                variant: None,
                field: 0,
                v: two,
            },
            O,
        );
        let bits = b_cal.op(
            e,
            OpKind::Field {
                base: param_opts,
                variant: None,
                field: 0,
            },
            u32_ty,
            O,
        );
        b_cal.terminate(e, RTerm::Return(Some(bits)));
    } else {
        let bits = b_cal.op(
            e,
            OpKind::Field {
                base: param_opts,
                variant: None,
                field: 0,
            },
            u32_ty,
            O,
        );
        let b_zero = b_cal.block();
        let b_other = b_cal.block();
        b_cal.terminate(
            e,
            RTerm::Switch {
                scrut: bits,
                scrut_ty: u32_ty,
                cases: vec![SwitchCase::bare(0, b_zero)],
                default: BlockTarget::bare(b_other),
            },
        );
        let c11 = b_cal.op(
            b_zero,
            OpKind::Const(ConstTree::Scalar {
                bits: 11,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        b_cal.terminate(b_zero, RTerm::Return(Some(c11)));
        let c99 = b_cal.op(
            b_other,
            OpKind::Const(ConstTree::Scalar {
                bits: 99,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        b_cal.terminate(b_other, RTerm::Return(Some(c99)));
    }
    b_cal
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("callee verifies")
        .into_abi_rewritten_unchanged()
}

fn run_transparent_scalar_param_case(
    case: TransparentScalarMutCase,
) -> mires_jir_ssa::repr::VerifiedFunc<mires_jir_ssa::repr::AbiRewritten> {
    use crate::item::ItemKind;
    use crate::lower::js::host::{ItemEntry, ItemIndex};
    use crate::opts::Opts;
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, PreAbi, RCallee, RTerm};
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, ConstTree, DefinitionId, ItemId, Signature,
    };
    use mires_object::jir::types::IntWidth;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    const O: OriginId = OriginId(0);
    let (mut interns, u32_ty, options_ty) = make_transparent_options_interns();
    let callee_sym = interns.intern_str("consume_options");
    let callee_item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 91,
        },
        instantiation: 0,
    };
    let caller_item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 92,
        },
        instantiation: 0,
    };
    let f_cal = build_transparent_options_callee(&interns, callee_item, u32_ty, options_ty, case);

    let mut b_c = FuncBuilder::new(
        caller_item,
        Signature {
            abi: AbiSignature::default(),
            arguments: Vec::new(),
            result: u32_ty,
        },
    );
    let ec = FuncBuilder::ENTRY;
    let mk_call = |b: &mut FuncBuilder, arg| {
        b.op(
            ec,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_item,
                    link_name: callee_sym,
                },
                semantic: CallSemantic::Ordinary,
                args: vec![arg],
                track_caller: CallerLocation::NotTracked,
            },
            u32_ty,
            O,
        )
    };
    let c0 = b_c.op(
        ec,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        options_ty,
        O,
    );
    let ret = match case {
        TransparentScalarMutCase::UnmutatedCopy => {
            let _r0 = mk_call(&mut b_c, c0);
            let copy = b_c.op(ec, OpKind::Copy(c0), options_ty, O);
            mk_call(&mut b_c, copy)
        }
        TransparentScalarMutCase::MutatedCopy => {
            let _r0 = mk_call(&mut b_c, c0);
            let copy = b_c.op(ec, OpKind::Copy(c0), options_ty, O);
            let two = b_c.op(
                ec,
                OpKind::Const(ConstTree::Scalar {
                    bits: 2,
                    width: IntWidth::W32,
                }),
                u32_ty,
                O,
            );
            b_c.effect(
                ec,
                OpKind::SetField {
                    base: copy,
                    variant: None,
                    field: 0,
                    v: two,
                },
                O,
            );
            mk_call(&mut b_c, copy)
        }
        TransparentScalarMutCase::MutatedSourceBeforeCopy => {
            let two = b_c.op(
                ec,
                OpKind::Const(ConstTree::Scalar {
                    bits: 2,
                    width: IntWidth::W32,
                }),
                u32_ty,
                O,
            );
            b_c.effect(
                ec,
                OpKind::SetField {
                    base: c0,
                    variant: None,
                    field: 0,
                    v: two,
                },
                O,
            );
            let copy = b_c.op(ec, OpKind::Copy(c0), options_ty, O);
            mk_call(&mut b_c, copy)
        }
        TransparentScalarMutCase::CalleeMutatesParam => mk_call(&mut b_c, c0),
    };
    b_c.terminate(ec, RTerm::Return(Some(ret)));
    let f_c = b_c
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("caller verifies")
        .into_abi_rewritten_unchanged();

    let shared_interns = Arc::new(interns);
    let mk_item = |name: &str| {
        let mut it = make_generated_link_item(
            JsName::new(name.to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            name,
        );
        it.crate_name = "app".to_owned();
        it.jir = crate::item::LinkJir::from_summary_with_interns(
            ItemSummary::synthetic_available(JsName::from(name), None),
            Arc::clone(&shared_interns),
        );
        it
    };
    let n_cal = JsName::new("consume_options".to_owned());
    let n_c = JsName::new("caller".to_owned());
    let mut table = BTreeMap::new();
    table.insert(n_cal.clone(), mk_item("consume_options"));
    table.insert(n_c.clone(), mk_item("caller"));
    let live = BTreeSet::from([n_cal.clone(), n_c.clone()]);
    let mut funcs = BTreeMap::from([(n_cal.clone(), Ok(f_cal)), (n_c, Ok(f_c))]);
    let mut items = ItemIndex::new();
    items.insert(
        callee_item,
        ItemEntry {
            name: n_cal.as_str().to_owned(),
            params: Some(1),
            result: Some(u32_ty),
            arguments: vec![options_ty],
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );
    let repr = ReprOutcome::default();
    let opts = Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let str_region = InstalledStrRegion::UniformBytes;
    let _ = optimize_whole_program_post_dce(
        &mut funcs,
        PostDceInput {
            table: &table,
            live: &live,
            items: &items,
            repr: &repr,
            str_region: &str_region,
            opts: &opts,
            can_use_native_string: &|_| false,
            pinned_loc_items: None,
        },
    );
    funcs
        .remove(&n_cal)
        .expect("callee present")
        .expect("callee ok")
}

#[test]
fn post_dce_does_not_fold_transparent_scalar_param_when_caller_mutates_copy() {
    use mires_jir_ssa::repr::OpKind;
    use mires_object::jir::semantic::ConstTree;
    use mires_object::jir::types::IntWidth;

    // Positive control: unmutated `Const(0)` + `Copy(c0)` folds `param_opts`.
    let folded = run_transparent_scalar_param_case(TransparentScalarMutCase::UnmutatedCopy);
    assert_eq!(
        count_value_uses(folded.as_func(), folded.params()[0]),
        0,
        "unmutated transparent scalar copies must fold callee parameter"
    );

    // Negative: `copy = Copy(c0); SetField(copy, 0, 2); Call(copy)` must NOT fold to 0.
    let kept = run_transparent_scalar_param_case(TransparentScalarMutCase::MutatedCopy);
    assert_eq!(
        count_value_uses(kept.as_func(), kept.params()[0]),
        1,
        "mutated copy of transparent scalar const must NOT fold callee parameter"
    );
    assert!(
        !kept.blocks.iter().any(|b| b.plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                })
            )
        })),
        "callee must NOT receive injected Const(0) when caller mutates copy via SetField"
    );
    assert!(
        kept.blocks.iter().any(|b| b.plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 99,
                    width: IntWidth::W32,
                })
            )
        })),
        "non-zero branch must be preserved when caller mutates copy"
    );
}

#[test]
fn post_dce_does_not_fold_transparent_scalar_param_when_source_mutated_before_copy() {
    use mires_jir_ssa::repr::OpKind;
    use mires_object::jir::semantic::ConstTree;
    use mires_object::jir::types::IntWidth;

    let kept = run_transparent_scalar_param_case(TransparentScalarMutCase::MutatedSourceBeforeCopy);
    assert_eq!(
        count_value_uses(kept.as_func(), kept.params()[0]),
        1,
        "copy from a source mutated via SetField must NOT fold callee parameter"
    );
    assert!(
        !kept.blocks.iter().any(|b| b.plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                })
            )
        })),
        "callee must NOT receive injected Const(0) when source was mutated before Copy"
    );
    assert!(
        kept.blocks.iter().any(|b| b.plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 99,
                    width: IntWidth::W32,
                })
            )
        })),
        "non-zero branch must be preserved when source was mutated before Copy"
    );
}

#[test]
fn post_dce_does_not_fold_transparent_scalar_param_when_callee_mutates_param() {
    use mires_jir_ssa::repr::OpKind;
    use mires_object::jir::semantic::ConstTree;
    use mires_object::jir::types::IntWidth;

    let kept = run_transparent_scalar_param_case(TransparentScalarMutCase::CalleeMutatesParam);
    let param_v = kept.params()[0];
    assert_eq!(
        count_value_uses(kept.as_func(), param_v),
        2,
        "callee parameter mutated via SetField must NOT be replaced with Const"
    );
    assert!(
        !kept.blocks.iter().any(|b| b.plain_ops.iter().any(|op| {
            matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                })
            )
        })),
        "callee must NOT receive injected Const(0) when it mutates its own param"
    );
    assert!(
        kept.blocks.iter().any(|b| b
            .plain_ops
            .iter()
            .any(|op| { matches!(op.kind, OpKind::SetField { base, .. } if base == param_v) })),
        "SetField in callee must still target the original param"
    );
}

#[test]
fn fold_unused_custom_panic_hook_recognizes_body_semantic_and_thin_flags() {
    use crate::item::{ItemKind, LinkJir};
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, PreAbi, RCallee, RTerm};
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, FnBody, ItemId,
        Signature, StandardOperation,
    };
    use mires_object::jir::summary::{SummaryPayload, ThinFlags, ThinSummary, ThinSummaryKind};
    use mires_object::jir::types::{
        IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeId, TypeKind,
    };
    use std::collections::BTreeMap;
    use std::sync::Arc;

    const O: OriginId = OriginId(0);
    let mut interns = Interns::new();
    let bool_ty = TypeId(1);
    interns.types.insert(TypeDescriptor {
        id: bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(bool_ty),
    });
    let hook_sym = interns.intern_str("custom_hook_check");
    let shared_interns = Arc::new(interns);

    let hook_item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 1,
        },
        instantiation: 0,
    };
    let caller_item = ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 2,
        },
        instantiation: 0,
    };

    let make_funcs = || {
        let mut b_h = FuncBuilder::new(
            hook_item,
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: bool_ty,
            },
        );
        let t = b_h.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        b_h.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(t)));
        let f_h = b_h
            .finish()
            .into_verified::<PreAbi>(&shared_interns.types)
            .expect("hook verifies");

        let mut b_c = FuncBuilder::new(
            caller_item,
            Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: bool_ty,
            },
        );
        let res = b_c.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: hook_item,
                    link_name: hook_sym,
                },
                args: Vec::new(),
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Standard(StandardOperation::PanicHasCustomHook),
            },
            bool_ty,
            O,
        );
        b_c.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
        let f_c = b_c
            .finish()
            .into_verified::<PreAbi>(&shared_interns.types)
            .expect("caller verifies");

        BTreeMap::from([
            (JsName::new("custom_hook_check".to_owned()), Ok(f_h)),
            (JsName::new("caller".to_owned()), Ok(f_c)),
        ])
    };

    let make_semantic_item = |name: &str, sem: BodySemantic| {
        let mut it = make_generated_link_item(
            JsName::new(name.to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            "renamed::symbol",
        );
        let body = Body::Function(FnBody {
            item: hook_item,
            semantic: sem,
            signature: Signature {
                abi: AbiSignature::default(),
                arguments: Vec::new(),
                result: bool_ty,
            },
            locals: Default::default(),
            blocks: Default::default(),
        });
        it.jir = LinkJir::from_decoded(
            ItemSummary::synthetic_available(JsName::from(name), Some(hook_item)),
            body,
            OriginTable::empty(hook_sym),
            Arc::clone(&shared_interns),
        );
        it
    };

    let make_thin_item = |name: &str, flags: ThinFlags| {
        let mut it = make_generated_link_item(
            JsName::new(name.to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            "renamed::symbol",
        );
        let mut summary = ItemSummary::synthetic_available(JsName::from(name), None);
        if let SummaryPayload::Available { thin, .. } = &mut summary.payload {
            *thin = Some(ThinSummary::new(flags, 0, ThinSummaryKind::Static));
        }
        it.jir = LinkJir::from_summary_with_interns(summary, Arc::clone(&shared_interns));
        it
    };

    // 1. BodySemantic(PanicHasCustomHook) folds to false when no PanicHookInstall is live.
    let n_hook = JsName::new("custom_hook_check".to_owned());
    let n_caller = JsName::new("caller".to_owned());
    let n_install = JsName::new("install_hook".to_owned());
    let mut table = BTreeMap::from([
        (
            n_hook.clone(),
            make_semantic_item(
                "custom_hook_check",
                BodySemantic::Standard(StandardOperation::PanicHasCustomHook),
            ),
        ),
        (
            n_caller.clone(),
            make_semantic_item("caller", BodySemantic::Ordinary),
        ),
    ]);
    let live = BTreeSet::from([n_hook.clone(), n_caller.clone()]);
    let mut funcs = make_funcs();
    fold_unused_custom_panic_hook(&mut table, &live, &mut funcs);
    assert!(
        funcs[&n_caller]
            .as_ref()
            .unwrap()
            .blocks[mires_jir_ssa::repr::RBlockId(0)]
            .plain_ops
            .iter()
            .any(|op| matches!(
                op.kind,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                })
            )),
        "BodySemantic(PanicHasCustomHook) must fold call sites to false when no hook installer is live"
    );

    // 2. Live PanicHookInstall (via ThinFlags::IS_PANIC_HOOK_INSTALL) prevents folding.
    table.insert(
        n_install.clone(),
        make_thin_item("install_hook", ThinFlags::IS_PANIC_HOOK_INSTALL),
    );
    let live_with_install = BTreeSet::from([n_hook, n_caller.clone(), n_install]);
    let mut funcs_kept = make_funcs();
    fold_unused_custom_panic_hook(&mut table, &live_with_install, &mut funcs_kept);
    assert!(
        funcs_kept[&n_caller].as_ref().unwrap().blocks[mires_jir_ssa::repr::RBlockId(0)]
            .plain_ops
            .iter()
            .any(|op| matches!(op.kind, OpKind::Call { .. })),
        "live IS_PANIC_HOOK_INSTALL must block folding has_custom_hook"
    );
}

#[test]
fn const_params_ignores_host_marker_dummy_stub_caller() {
    use crate::item::{ItemKind, LinkJir};
    use crate::lower::js::host::{ItemEntry, ItemIndex};
    use crate::opts::Opts;
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, PreAbi, RCallee, RTerm};
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, FnBody,
        HostPayload, ItemId, Signature,
    };
    use mires_object::jir::types::{
        IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeId, TypeKind,
    };
    use std::collections::BTreeMap;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    const O: OriginId = OriginId(0);
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let bool_ty = TypeId(2);
    let nz1 = NonZeroU64::new(1).unwrap();
    interns.types.insert(TypeDescriptor {
        id: unit,
        name: None,
        kind: TypeKind::Tuple(vec![]),
        layout: LayoutFacts::sized(0, nz1),
        js: JsFacts::plain(unit),
    });
    interns.types.insert(TypeDescriptor {
        id: bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, nz1),
        js: JsFacts::plain(bool_ty),
    });

    let section_str = interns.intern_str("mires.host.onsettled");
    let stub_sym = interns.intern_str("on_settled_stub");
    let cb_sym = interns.intern_str("settle_cb");
    let poll_sym = interns.intern_str("poll_entry");

    let mk_id = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 7,
            local_hash: h,
        },
        instantiation: 0,
    };
    let poll_id = mk_id(1);
    let stub_id = mk_id(2);
    let cb_id = mk_id(3);

    let shared_interns = Arc::new(interns);
    let mk_item = |name: &str, id: ItemId, sym, root: bool| {
        let mut it = make_generated_link_item(
            JsName::new(name.to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            name,
        );
        it.crate_name = "test".to_owned();
        if root {
            it.linkage = crate::item::Linkage::rooted(JsName::new(name.to_owned()));
        }
        let body = Body::Function(FnBody {
            item: id,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                abi: AbiSignature::default(),
                arguments: vec![],
                result: unit,
            },
            locals: Default::default(),
            blocks: Default::default(),
        });
        it.jir = LinkJir::from_decoded(
            ItemSummary::synthetic_available(JsName::from(name), Some(id)),
            body,
            OriginTable::empty(sym),
            Arc::clone(&shared_interns),
        );
        it
    };

    // `poll_entry` calls `on_settled_stub()` via `CallSemantic::Host(Marker)`.
    let poll_vf = {
        let mut b = FuncBuilder::new(
            poll_id,
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![],
                result: unit,
            },
        );
        let _ = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: stub_id,
                    link_name: stub_sym,
                },
                args: vec![],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: section_str,
                    def: stub_id.definition,
                    helpers: vec![],
                }),
            },
            unit,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        b.finish()
            .into_verified::<PreAbi>(&shared_interns.types)
            .unwrap()
            .into_abi_rewritten_unchanged()
    };

    // Dummy host marker stub `on_settled_stub` calls `settle_cb(true)` solely to force
    // monomorphization — this dummy `true` must NOT be propagated into `settle_cb`.
    let stub_vf = {
        let mut b = FuncBuilder::new(
            stub_id,
            Signature {
                abi: AbiSignature::default(),
                arguments: vec![],
                result: unit,
            },
        );
        let t = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        let _ = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: cb_id,
                    link_name: cb_sym,
                },
                args: vec![t],
                track_caller: CallerLocation::NotTracked,
                semantic: CallSemantic::Ordinary,
            },
            unit,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        b.finish()
            .into_verified::<PreAbi>(&shared_interns.types)
            .unwrap()
            .into_abi_rewritten_unchanged()
    };

    // `settle_cb(ok: bool) -> bool` returns `ok`.
    let cb_vf = {
        let mut b = FuncBuilder::new(
            cb_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![bool_ty],
                result: bool_ty,
            },
        );
        let p0 = b.param(bool_ty, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p0)));
        b.finish()
            .into_verified::<PreAbi>(&shared_interns.types)
            .unwrap()
            .into_abi_rewritten_unchanged()
    };

    let n_poll = JsName::new("poll_entry".to_owned());
    let n_stub = JsName::new("on_settled_stub".to_owned());
    let n_cb = JsName::new("settle_cb".to_owned());
    let table = BTreeMap::from([
        (
            n_poll.clone(),
            mk_item("poll_entry", poll_id, poll_sym, true),
        ),
        (
            n_stub.clone(),
            mk_item("on_settled_stub", stub_id, stub_sym, false),
        ),
        (n_cb.clone(), mk_item("settle_cb", cb_id, cb_sym, false)),
    ]);
    let live = BTreeSet::from([n_poll.clone(), n_stub.clone(), n_cb.clone()]);
    let mut funcs = BTreeMap::from([
        (n_poll, Ok(poll_vf)),
        (n_stub, Ok(stub_vf)),
        (n_cb.clone(), Ok(cb_vf)),
    ]);
    let mk_entry = |name: &str, params: usize, result: TypeId, arguments: Vec<TypeId>| ItemEntry {
        name: name.to_owned(),
        params: Some(params),
        result: Some(result),
        arguments,
        caller_location: false,
        caller_location_def: None,
        is_core: false,
        is_zst_closure_receiver: false,
        standard: None,
    };
    let items: ItemIndex = BTreeMap::from([
        (poll_id, mk_entry("poll_entry", 0, unit, vec![])),
        (stub_id, mk_entry("on_settled_stub", 0, unit, vec![])),
        (cb_id, mk_entry("settle_cb", 1, bool_ty, vec![bool_ty])),
    ]);
    let repr = ReprOutcome::default();
    let opts = Opts::default().with_optimized();
    let interns_meta = super::scan::InternsMetaMap::build(&table, &live);
    let scans = super::scan::build_post_dce_fn_scans(
        &table,
        &live,
        &funcs,
        &interns_meta,
        None,
        false,
        None,
    );
    let mut mutated = BTreeSet::new();
    let mut eligible = BTreeSet::new();
    super::const_params::propagate_uniform_const_scalar_params(
        &table,
        &live,
        &mut funcs,
        &items,
        &repr,
        &opts,
        &scans,
        &mut mutated,
        &mut eligible,
    );

    let cb_after = funcs[&n_cb].as_ref().unwrap();
    let p0 = cb_after.params()[0];
    assert_eq!(
        cb_after.blocks[mires_jir_ssa::repr::RBlockId(0)].term,
        RTerm::Return(Some(p0)),
        "host marker dummy stub passing constant `true` must never constant-fold callback param `ok`"
    );
}

#[test]
fn pinned_loc_items_prevent_stripping_caller_location_in_post_dce() {
    use crate::item::{ItemKind, LinkJir};
    use crate::lower::js::host::{ItemEntry, ItemIndex};
    use crate::opts::Opts;
    use mires_jir_ssa::repr::{FuncBuilder, OpKind, PreAbi, RCallee, RTerm};
    use mires_object::item::{ItemSummary, JsName};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, FnBody, ItemId,
        Signature,
    };
    use mires_object::jir::types::{
        IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeId, TypeKind,
    };
    use std::collections::BTreeMap;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    const O: OriginId = OriginId(0);
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let loc_ty = TypeId(77);
    let nz1 = NonZeroU64::new(1).unwrap();
    let nz4 = NonZeroU64::new(4).unwrap();
    interns.types.insert(TypeDescriptor {
        id: unit,
        name: None,
        kind: TypeKind::Tuple(vec![]),
        layout: LayoutFacts::sized(0, nz1),
        js: JsFacts::plain(unit),
    });
    interns.types.insert(TypeDescriptor {
        id: loc_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(loc_ty),
    });
    let callee_sym = interns.intern_str("pinned_callee");
    let caller_sym = interns.intern_str("pinned_caller");
    let shared_interns = Arc::new(interns);
    let mk_id = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 7,
            local_hash: h,
        },
        instantiation: 0,
    };
    let callee_id = mk_id(710);
    let caller_id = mk_id(711);

    // Callee has an unused trailing `$loc` param that `post_dce` would strip if unpinned.
    let callee_vf = {
        let mut b = FuncBuilder::new(
            callee_id,
            Signature {
                abi: AbiSignature {
                    parameters: 1,
                    caller_location: true,
                    ..AbiSignature::default()
                },
                arguments: vec![loc_ty],
                result: unit,
            },
        );
        let _loc = b.param(loc_ty, O);
        let u = b.op(FuncBuilder::ENTRY, OpKind::Const(ConstTree::Unit), unit, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(u)));
        b.finish()
            .into_verified::<PreAbi>(&shared_interns.types)
            .unwrap()
            .into_abi_rewritten_unchanged()
    };
    let caller_vf = {
        let mut b = FuncBuilder::new(
            caller_id,
            Signature {
                abi: AbiSignature {
                    parameters: 0,
                    ..AbiSignature::default()
                },
                arguments: vec![],
                result: unit,
            },
        );
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_id,
                    link_name: callee_sym,
                },
                args: vec![],
                track_caller: CallerLocation::Site(mires_object::jir::origin::SourceFactId(0)),
                semantic: CallSemantic::Ordinary,
            },
            unit,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        b.finish()
            .into_verified::<PreAbi>(&shared_interns.types)
            .unwrap()
            .into_abi_rewritten_unchanged()
    };

    let n_callee = JsName::new("pinned_callee".to_owned());
    let n_caller = JsName::new("pinned_caller".to_owned());
    let mk_item = |name: &str, id: ItemId, sym, exported: bool| {
        let mut it = make_generated_link_item(
            JsName::new(name.to_owned()),
            ItemKind::Fn,
            BTreeSet::new(),
            name,
        );
        it.crate_name = "app".to_owned();
        if exported {
            it.linkage = crate::item::Linkage::rooted(JsName::new(name.to_owned()));
        }
        let body = Body::Function(FnBody {
            item: id,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                abi: AbiSignature::default(),
                arguments: vec![],
                result: unit,
            },
            locals: Default::default(),
            blocks: Default::default(),
        });
        it.jir = LinkJir::from_decoded(
            ItemSummary::synthetic_available(JsName::from(name), Some(id)),
            body,
            OriginTable::empty(sym),
            Arc::clone(&shared_interns),
        );
        it
    };
    let table = BTreeMap::from([
        (
            n_callee.clone(),
            mk_item("pinned_callee", callee_id, callee_sym, false),
        ),
        (
            n_caller.clone(),
            mk_item("pinned_caller", caller_id, caller_sym, true),
        ),
    ]);
    let live = BTreeSet::from([n_callee.clone(), n_caller.clone()]);
    let items: ItemIndex = BTreeMap::from([
        (
            callee_id,
            ItemEntry {
                name: "pinned_callee".to_owned(),
                params: Some(1),
                result: Some(unit),
                arguments: vec![loc_ty],
                caller_location: true,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        ),
        (
            caller_id,
            ItemEntry {
                name: "pinned_caller".to_owned(),
                params: Some(0),
                result: Some(unit),
                arguments: vec![],
                caller_location: false,
                caller_location_def: None,
                is_core: false,
                is_zst_closure_receiver: false,
                standard: None,
            },
        ),
    ]);
    let repr = ReprOutcome::default();
    let str_region = InstalledStrRegion::UniformBytes;
    let opts = Opts::default().with_optimized();
    let pinned = BTreeSet::from([callee_id]);

    let mut funcs_pinned = BTreeMap::from([
        (n_callee.clone(), Ok(callee_vf.clone())),
        (n_caller.clone(), Ok(caller_vf.clone())),
    ]);
    let out_pinned = optimize_whole_program_post_dce(
        &mut funcs_pinned,
        PostDceInput {
            table: &table,
            live: &live,
            items: &items,
            repr: &repr,
            str_region: &str_region,
            opts: &opts,
            can_use_native_string: &|_| false,
            pinned_loc_items: Some(&pinned),
        },
    );
    assert!(
        !out_pinned.stripped_loc_items.contains(&callee_id),
        "pinned_loc_items must keep callee_id caller_location intact"
    );
    assert!(
        funcs_pinned[&n_callee]
            .as_ref()
            .unwrap()
            .sig
            .abi
            .caller_location,
        "pinned callee must retain caller_location param"
    );

    let mut funcs_unpinned = BTreeMap::from([(n_callee, Ok(callee_vf)), (n_caller, Ok(caller_vf))]);
    let out_unpinned = optimize_whole_program_post_dce(
        &mut funcs_unpinned,
        PostDceInput {
            table: &table,
            live: &live,
            items: &items,
            repr: &repr,
            str_region: &str_region,
            opts: &opts,
            can_use_native_string: &|_| false,
            pinned_loc_items: None,
        },
    );
    assert!(
        out_unpinned.stripped_loc_items.contains(&callee_id),
        "unpinned unused caller_location callee should still be stripped"
    );
}
