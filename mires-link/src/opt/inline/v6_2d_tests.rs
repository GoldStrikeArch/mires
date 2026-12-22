use super::cost::{CostModel, CostPolicy, SiteCostInput, SiteFlags};
use super::eligibility::{
    callee_always_diverges, callee_invoke_safe, cold_diverging_blocks, has_non_baseline_carrier,
    is_const_char_arg, is_core_encode_utf8_const_link_name, is_direct_alloc_call,
    is_protected_core_slice_standard_op, is_protected_primitive_slice_cmp, traces_to_str_ptr,
    Criterion,
};
use super::*;
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{BlockTarget, Carrier, FuncBuilder, OpKind, RCallee, RTerm, SwitchCase};
use crate::jir::semantic::{AbiSignature, ConstTree, DefinitionId, InlineHint, ItemId, Signature};

fn make_sig(params: usize, ty: TypeId) -> Signature {
    Signature {
        abi: AbiSignature {
            parameters: params as u16,
            spread: None,
            caller_location: false,
            inline: InlineHint::None,
        },
        arguments: vec![ty; params],
        result: ty,
    }
}

#[test]
fn matching_committed_carriers_are_accepted_while_mismatched_and_virtual_are_refused() {
    let ty = TypeId(1);
    let item_f = ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: 1,
        },
        instantiation: 0,
    };
    let item_g = ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: 2,
        },
        instantiation: 0,
    };

    let mut g_b = FuncBuilder::new(item_g, make_sig(1, ty));
    let gp = g_b.param(ty, OriginId(0));
    g_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(gp)));
    let mut g = g_b.finish();
    g.values[gp].carrier = Carrier::NativeBox;

    let mut f_b = FuncBuilder::new(item_f, make_sig(1, ty));
    let fp = f_b.param(ty, OriginId(0));
    let call_res = f_b.op(FuncBuilder::ENTRY, OpKind::Copy(fp), ty, OriginId(0));
    f_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(call_res)));
    let mut f = f_b.finish();

    // 1. Matching NativeBox -> NativeBox boundary is allowed!
    f.values[fp].carrier = Carrier::NativeBox;
    f.values[call_res].carrier = Carrier::NativeBox;
    assert!(
        !has_non_baseline_carrier(&f, &g, &[fp], Some(call_res)),
        "matching committed NativeBox carriers must be spliceable"
    );

    // 2. Matching HostString -> HostString boundary is allowed!
    f.values[fp].carrier = Carrier::FmtKernel;
    f.values[call_res].carrier = Carrier::FmtKernel;
    g.values[gp].carrier = Carrier::FmtKernel;
    assert!(
        !has_non_baseline_carrier(&f, &g, &[fp], Some(call_res)),
        "matching committed HostString carriers must be spliceable"
    );

    // 3. Mismatched Baseline -> NativeBox boundary is refused!
    f.values[fp].carrier = Carrier::Baseline;
    g.values[gp].carrier = Carrier::NativeBox;
    assert!(
        has_non_baseline_carrier(&f, &g, &[fp], Some(call_res)),
        "mismatched carrier edge must be refused"
    );
}

#[test]
fn megafunction_caller_cap_blocks_bloating_past_speed_cap() {
    let speed_cost = CostModel::new(CostPolicy::SpeedFirst, 100_000);
    // A 15 KB caller has `caller_limit` capped at `SPEED_CALLER_CAP` (16_384 B), NOT 32 KB.
    assert_eq!(speed_cost.caller_limit(15_000), SPEED_CALLER_CAP);
    assert_eq!(speed_cost.caller_limit(25_000), SPEED_CALLER_CAP);
    assert_eq!(SPEED_CALLER_CAP, 16_384);
    assert_eq!(SPEED_HOT_LOOP_CALLER_CAP, 18_432);
    assert_eq!(SPEED_REPR_SOLE_CALLER_CAP, 131_072);
    assert_eq!(SPEED_REPR_SOLE_CALLEE_FOOTPRINT, 2_048);

    let size_cost = CostModel::new(CostPolicy::SizeFirst, 100_000);
    // Normal callers keep 2x headroom in size mode; giant callers cap at `SIZE_CALLER_CAP`.
    assert_eq!(size_cost.caller_limit(5_000), 10_000);
    assert_eq!(size_cost.caller_limit(15_000), SIZE_CALLER_CAP);
    assert_eq!(size_cost.caller_limit(50_000), SIZE_CALLER_CAP);
    const { assert!(SIZE_CALLER_CAP <= 24_576) };

    // Normal and hot-parser callers have unbounded probes; giant callers get progressively tighter probe caps.
    assert_eq!(caller_probe_budget(12, 2_000), None);
    assert_eq!(caller_probe_budget(256, 18_000), None);
    assert_eq!(caller_probe_budget(512, 18_000), Some(24));
    assert_eq!(caller_probe_budget(768, 18_000), Some(12));
    assert_eq!(caller_probe_budget(1_024, 18_000), Some(6));
    assert_eq!(caller_probe_budget(600, 64_000), Some(6));
}

#[test]
fn v8_invoke_safe_accepts_three_way_compare_and_mem_copy_intrinsics() {
    let ty = TypeId(1);
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: 99,
        },
        instantiation: 0,
    };
    for intrinsic in [
        "three_way_compare",
        "copy_nonoverlapping",
        "copy",
        "write_bytes",
    ] {
        let mut interns = Interns::new();
        let sym = interns.intern_str(intrinsic);
        let mut b = FuncBuilder::new(item, make_sig(2, ty));
        let p0 = b.param(ty, OriginId(0));
        let p1 = b.param(ty, OriginId(0));
        let res = b.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: sym,
                types: Vec::new(),
                args: vec![p0, p1],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            ty,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(res)));
        let func = b.finish();
        assert!(
            callee_invoke_safe(&func, &interns),
            "expected `{intrinsic}` to be invoke-safe"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "self-contained TypeTable fixture covering protected slice ops and bstr tracing"
)]
fn v8_protected_core_slice_ops_and_str_derived_byte_slice_helpers() {
    use crate::jir::repr::Root;
    use crate::jir::semantic::{CastKind, StandardOperation};
    use crate::jir::types::{
        FieldIdx, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
        StructMeta, TypeDescriptor,
    };
    use mires_object::index_vec::IndexVec;

    let mk_td = |id: u128, kind: TypeKind, size: u64| -> TypeDescriptor {
        let tid = TypeId(id);
        let shape = match kind {
            TypeKind::Integer { signed, width } => JsShape::Int(IntFacts { signed, width }),
            _ => JsShape::Plain,
        };
        let is_indirect = matches!(kind, TypeKind::Array { .. });
        let byte_element = matches!(
            kind,
            TypeKind::Integer {
                width: IntWidth::W8,
                ..
            }
        );
        TypeDescriptor {
            id: tid,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: JsFacts {
                is_indirect,
                byte_element,
                shape,
                ..JsFacts::plain(tid)
            },
        }
    };

    let mut table = TypeTable::new();
    let (t_u8, t_u16, t_str, t_ref_str) = (TypeId(1), TypeId(2), TypeId(3), TypeId(4));
    let (t_slice_u8, t_ref_slice_u8, t_slice_u16, t_ref_slice_u16) =
        (TypeId(5), TypeId(6), TypeId(7), TypeId(8));
    let (t_arr2, t_ref_arr2, t_newtype_u16, t_slice_nt, t_ref_slice_nt) =
        (TypeId(9), TypeId(10), TypeId(11), TypeId(12), TypeId(13));
    let t_unit = TypeId(14);
    let t_char = TypeId(15);
    table.insert(mk_td(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
    ));
    table.insert(mk_td(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W16,
        },
        2,
    ));
    let mut str_d = mk_td(3, TypeKind::Str, 0);
    str_d.layout = mires_object::jir::types::LayoutFacts::unknown(false);
    table.insert(str_d);
    table.insert(mk_td(
        4,
        TypeKind::Reference {
            pointee: t_str,
            mutable: false,
        },
        8,
    ));
    for (id, elem) in [(5, t_u8), (7, t_u16), (12, t_newtype_u16)] {
        let mut sd = mk_td(id, TypeKind::Slice(elem), 0);
        sd.layout = mires_object::jir::types::LayoutFacts::unknown(false);
        table.insert(sd);
    }
    table.insert(mk_td(
        6,
        TypeKind::Reference {
            pointee: t_slice_u8,
            mutable: false,
        },
        8,
    ));
    table.insert(mk_td(
        8,
        TypeKind::Reference {
            pointee: t_slice_u16,
            mutable: false,
        },
        8,
    ));
    table.insert(mk_td(
        9,
        TypeKind::Array {
            element: t_u8,
            length: 2,
        },
        2,
    ));
    table.insert(mk_td(
        10,
        TypeKind::Reference {
            pointee: t_arr2,
            mutable: false,
        },
        4,
    ));
    let mut nt_d = mk_td(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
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
        2,
    );
    nt_d.js.peeled = t_u16;
    nt_d.js.transparent = Some(crate::jir::types::TransparentField {
        field: FieldIdx(0),
        ty: t_u16,
    });
    table.insert(nt_d);
    table.insert(mk_td(
        13,
        TypeKind::Reference {
            pointee: t_slice_nt,
            mutable: false,
        },
        8,
    ));
    table.insert(mk_td(14, TypeKind::Tuple(Vec::new()), 0));
    table.insert(mk_td(15, TypeKind::Char, 4));

    // Protected slice::cmp: protects &[u16], does NOT protect &[u8] or newtype &[Rev(u16)].
    let mk_cmp = |slice_ty: TypeId| {
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 10,
            },
            instantiation: 0,
        };
        let mut b = FuncBuilder::new(item, make_sig(2, slice_ty));
        let p0 = b.param(slice_ty, OriginId(0));
        let _ = b.param(slice_ty, OriginId(0));
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p0)));
        b.finish()
    };
    let cmp_u16 = mk_cmp(t_ref_slice_u16);
    let cmp_u8 = mk_cmp(t_ref_slice_u8);
    let cmp_nt = mk_cmp(t_ref_slice_nt);
    assert!(is_protected_primitive_slice_cmp(&cmp_u16, &table));
    assert!(!is_protected_primitive_slice_cmp(&cmp_u8, &table));
    assert!(!is_protected_primitive_slice_cmp(&cmp_nt, &table));

    // Semantic StandardOperation tags protect core slice/ptr operations without parsing manglings.
    for std_op in [
        StandardOperation::SliceReverse,
        StandardOperation::SliceRevSwap,
        StandardOperation::PtrSwapNonOverlapping,
    ] {
        assert!(is_protected_core_slice_standard_op(
            &cmp_u8,
            &table,
            Some(std_op)
        ));
    }
    assert!(is_protected_core_slice_standard_op(
        &cmp_u16,
        &table,
        Some(StandardOperation::SliceCmp)
    ));
    assert!(is_protected_core_slice_standard_op(
        &cmp_u16,
        &table,
        Some(StandardOperation::SliceCmpU16)
    ));
    assert!(!is_protected_core_slice_standard_op(
        &cmp_u8,
        &table,
        Some(StandardOperation::SliceCmp)
    ));
    assert!(!is_protected_core_slice_standard_op(
        &cmp_nt,
        &table,
        Some(StandardOperation::SliceCmp)
    ));
    assert!(!is_protected_core_slice_standard_op(
        &cmp_u16,
        &table,
        Some(StandardOperation::SliceAlignTo)
    ));
    assert!(!is_protected_core_slice_standard_op(&cmp_u16, &table, None));
    assert!(is_core_encode_utf8_const_link_name(
        "core$char$methods$impl_encode_utf8$h0123456789abcdef"
    ));
    assert!(!is_core_encode_utf8_const_link_name(
        "core$char$methods$encode_utf8_raw_unchecked$h0123456789abcdef"
    ));

    // `traces_to_str_ptr`: true for `&str` -> `&[u8]` transmute, false for `&[u8; 2]` coercion.
    let caller_item = ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 1,
        },
        instantiation: 0,
    };
    let mut fb = FuncBuilder::new(caller_item, make_sig(2, t_unit));
    let p_str = fb.param(t_ref_str, OriginId(0));
    let p_arr = fb.param(t_ref_arr2, OriginId(0));
    let bytes_from_str = fb.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: p_str,
            from: t_ref_str,
            to: t_ref_slice_u8,
        },
        t_ref_slice_u8,
        OriginId(0),
    );
    let bytes_from_arr = fb.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: p_arr,
            from: t_ref_arr2,
            to: t_ref_slice_u8,
        },
        t_ref_slice_u8,
        OriginId(0),
    );
    let reborrowed_str_bytes = fb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(bytes_from_str),
            path: Vec::new(),
            mutable: false,
        },
        t_ref_slice_u8,
        OriginId(0),
    );
    let ch_const = fb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 46,
            width: IntWidth::W32,
        }),
        t_char,
        OriginId(0),
    );
    fb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let caller = fb.finish();
    assert!(traces_to_str_ptr(
        &caller,
        &table,
        RBlockId(0),
        bytes_from_str
    ));
    assert!(traces_to_str_ptr(
        &caller,
        &table,
        RBlockId(0),
        reborrowed_str_bytes
    ));
    assert!(!traces_to_str_ptr(
        &caller,
        &table,
        RBlockId(0),
        bytes_from_arr
    ));
    assert!(is_const_char_arg(&caller, RBlockId(0), ch_const));
    assert!(!is_const_char_arg(&caller, RBlockId(0), p_str));
}

#[test]
fn direct_alloc_guard_blocks_rust_dealloc_as_well_as_alloc_and_realloc() {
    let mut interns = Interns::new();
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 77,
        },
        instantiation: 0,
    };

    for sym in ["alloc", "realloc", "dealloc"] {
        let member = interns.intern_str(sym);
        assert!(
            is_direct_alloc_call(
                &RCallee::Runtime {
                    member,
                    sysroot: false,
                },
                &interns
            ),
            "runtime helper `{sym}` must be guarded"
        );
    }
    for sym in [
        "__rust_alloc",
        "__rust_alloc_zeroed",
        "__rust_realloc",
        "__rust_dealloc",
    ] {
        let symbol = interns.intern_str(sym);
        assert!(
            is_direct_alloc_call(
                &RCallee::Foreign {
                    definition: item.definition,
                    symbol,
                },
                &interns
            ),
            "foreign `{sym}` must be guarded"
        );
        assert!(
            is_direct_alloc_call(
                &RCallee::Direct {
                    item,
                    link_name: symbol,
                },
                &interns,
            ),
            "direct `{sym}` must be guarded"
        );
    }
    for sym in [
        "alloc$alloc$alloc$h0123456789abcdef",
        "alloc$alloc$alloc_zeroed$h0123456789abcdef",
        "alloc$alloc$realloc$h0123456789abcdef",
        "alloc$alloc$dealloc$h0123456789abcdef",
    ] {
        let link_name = interns.intern_str(sym);
        assert!(
            is_direct_alloc_call(&RCallee::Direct { item, link_name }, &interns),
            "mangled `{sym}` must be guarded"
        );
    }
    let ordinary = interns.intern_str("my_crate$helper$h0123");
    assert!(!is_direct_alloc_call(
        &RCallee::Direct {
            item,
            link_name: ordinary,
        },
        &interns,
    ));
}

#[test]
fn cold_diverging_callees_and_blocks_are_rejected_above_4kb_in_speed_first() {
    let ty = TypeId(1);
    let item_div = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 201,
        },
        instantiation: 0,
    };
    let item_ret = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 202,
        },
        instantiation: 0,
    };

    // Unconditionally diverging 2-block callee (zero `RTerm::Return`).
    let mut div_b = FuncBuilder::new(item_div, make_sig(1, ty));
    let dp = div_b.param(ty, OriginId(0));
    let trap = div_b.block();
    div_b.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: dp,
            scrut_ty: ty,
            cases: vec![SwitchCase::new(0, BlockTarget::new(trap, vec![]))],
            default: BlockTarget::new(trap, vec![]),
        },
    );
    div_b.terminate(trap, RTerm::Unreachable);
    let div_func = div_b.finish();
    assert!(callee_always_diverges(&div_func));

    // Caller CFG with returning path, self-loop path, and 2-block panic cascade.
    let mut cfg_b = FuncBuilder::new(item_ret, make_sig(1, ty));
    let cp = cfg_b.param(ty, OriginId(0));
    let ret_bb = cfg_b.block();
    let loop_bb = cfg_b.block();
    let panic_a = cfg_b.block();
    let panic_b = cfg_b.block();
    cfg_b.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: cp,
            scrut_ty: ty,
            cases: vec![
                SwitchCase::new(0, BlockTarget::new(ret_bb, vec![])),
                SwitchCase::new(1, BlockTarget::new(loop_bb, vec![])),
            ],
            default: BlockTarget::new(panic_a, vec![]),
        },
    );
    cfg_b.terminate(ret_bb, RTerm::Return(Some(cp)));
    cfg_b.terminate(loop_bb, RTerm::Goto(BlockTarget::new(loop_bb, vec![])));
    cfg_b.terminate(panic_a, RTerm::Goto(BlockTarget::new(panic_b, vec![])));
    cfg_b.terminate(panic_b, RTerm::Unreachable);
    let caller_func = cfg_b.finish();
    assert!(!callee_always_diverges(&caller_func));

    let looping = mires_object::index_vec::IndexVec::from(
        crate::opt::cfg::Cfg::of(&caller_func).looping_blocks(),
    );
    let cold_div = cold_diverging_blocks(&caller_func, &looping);
    assert!(!cold_div[FuncBuilder::ENTRY]);
    assert!(!cold_div[ret_bb]);
    assert!(!cold_div[loop_bb]);
    assert!(cold_div[panic_a]);
    assert!(cold_div[panic_b]);

    let site = Site {
        block: panic_a,
        op: 0,
        callee: JsName::new("panic_helper".to_owned()),
        host_boundary: false,
        has_track_caller: false,
    };
    let caller_name = JsName::new("hot_caller".to_owned());
    let speed_cost = CostModel::new(CostPolicy::SpeedFirst, 100_000);
    let mk_input = |bytes: u64, cold_diverging: bool| SiteCostInput {
        caller: &caller_name,
        site: &site,
        criterion: Criterion::SoleCaller,
        flags: SiteFlags::default()
            .with_if(SiteFlags::IS_SOLE, true)
            .with_if(SiteFlags::COLD_DIVERGING, cold_diverging),
        limit: speed_cost.caller_limit(bytes),
        bytes,
        after: bytes + 100,
        callee_bytes: 120,
        removed: 120,
        callee_func: &div_func,
    };

    // Above 4 KiB under SpeedFirst: cold-diverging callee/block is rejected even if sole + tiny.
    assert_eq!(
        speed_cost
            .evaluate_site(&mk_input(SPEED_COLD_DIVERGING_CALLER_CAP + 1, true))
            .err(),
        Some(InlineDecline::CostRejected)
    );
    // At or below 4 KiB under SpeedFirst: still allowed.
    assert!(speed_cost
        .evaluate_site(&mk_input(SPEED_COLD_DIVERGING_CALLER_CAP, true))
        .is_ok());
    // Non-diverging above 4 KiB under SpeedFirst: still allowed.
    assert!(speed_cost
        .evaluate_site(&mk_input(SPEED_COLD_DIVERGING_CALLER_CAP + 1_000, false))
        .is_ok());

    // SizeFirst preserves net <= 0 sole-caller compression regardless of cold_diverging.
    let size_cost = CostModel::new(CostPolicy::SizeFirst, 100_000);
    assert!(size_cost
        .evaluate_site(&mk_input(SPEED_COLD_DIVERGING_CALLER_CAP + 1_000, true))
        .is_ok());
}

#[test]
fn speed_first_large_caller_allows_shrinking_inlines_up_to_size_cap() {
    use crate::jir::semantic::CallSemantic;
    use crate::jir::StrId;
    let ty = TypeId(1);
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: 204,
        },
        instantiation: 0,
    };
    // Non-leaf wrapper (like `Vec::with_capacity` / `Vec::push` calling a slow path): not
    // `speed_tiny_exempt` or `speed_budget_free`, so capped by `SPEED_CALLER_CAP` unless shrinking.
    let mut wb = FuncBuilder::new(item, make_sig(1, ty));
    let wp = wb.param(ty, OriginId(0));
    let wcall = wb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 0,
                        local_hash: 205,
                    },
                    instantiation: 0,
                },
                link_name: StrId(1),
            },
            args: vec![wp],
            semantic: CallSemantic::Ordinary,
            track_caller: CallerLocation::None,
        },
        ty,
        OriginId(0),
    );
    wb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(wcall)));
    let wrapper = wb.finish();

    // Leaf helper with >180 B footprint (not `speed_tiny_exempt`, becomes `speed_hot_loop` in loop).
    let mut lb = FuncBuilder::new(item, make_sig(1, ty));
    let lp = lb.param(ty, OriginId(0));
    lb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(lp)));
    let leaf_helper = lb.finish();

    let site = Site {
        block: FuncBuilder::ENTRY,
        op: 0,
        callee: JsName::new("small_wrapper".to_owned()),
        host_boundary: false,
        has_track_caller: false,
    };
    let caller_name = JsName::new("large_thinlto_caller".to_owned());
    let speed_cost = CostModel::new(CostPolicy::SpeedFirst, 100_000);
    assert_eq!(speed_cost.caller_limit(18_000), SPEED_CALLER_CAP);

    // 1. 18 KB caller in SpeedFirst accepts a non-sole shrinking wrapper (`after <= bytes`).
    let mut input = SiteCostInput {
        caller: &caller_name,
        site: &site,
        criterion: Criterion::SmallCallee,
        flags: SiteFlags::default(),
        limit: speed_cost.caller_limit(18_000),
        bytes: 18_000,
        after: 17_950,
        callee_bytes: 200,
        removed: 0,
        callee_func: &wrapper,
    };
    assert!(
        speed_cost.evaluate_site(&input).is_ok(),
        "18 KB caller must accept net <= 0 shrinking inline in SpeedFirst"
    );

    // 2. 18 KB caller rejects a growing non-sole inline above `SPEED_CALLER_CAP`.
    input.after = 18_080;
    assert_eq!(
        speed_cost.evaluate_site(&input).err(),
        Some(InlineDecline::CostRejected),
        "growing non-sole inline must remain blocked past SPEED_CALLER_CAP"
    );

    // 3. 18 KB caller accepts a sole-caller helper whose net program delta is <= 0 up to SIZE_CALLER_CAP.
    input.criterion = Criterion::SoleCaller;
    input.flags.set(SiteFlags::IS_SOLE, true);
    input.callee_bytes = 600;
    input.removed = 600;
    input.after = 18_080;
    assert!(
        speed_cost.evaluate_site(&input).is_ok(),
        "18 KB caller must accept sole-caller net <= 0 inline up to SIZE_CALLER_CAP"
    );

    // 4. Monotonicity: a hot-loop leaf (`speed_budget_free`) in a 19.5 KB caller (past
    // `SPEED_HOT_LOOP_CALLER_CAP`) must also accept a shrinking inline up to `SIZE_CALLER_CAP`.
    input.criterion = Criterion::SmallCallee;
    input.flags.set(SiteFlags::IS_SOLE, false);
    input.flags.set(SiteFlags::IN_LOOP, true);
    input.callee_bytes = 240;
    input.removed = 0;
    input.bytes = 19_500;
    input.limit = speed_cost.caller_limit(19_500);
    input.after = 19_450;
    input.callee_func = &leaf_helper;
    assert!(
        speed_cost.evaluate_site(&input).is_ok(),
        "shrinking hot-loop leaf in (SPEED_HOT_LOOP_CALLER_CAP..=SIZE_CALLER_CAP] must not get a tighter limit than cold sites"
    );

    // 5. Megafunctions beyond `SIZE_CALLER_CAP` remain blocked for non-trivial shrinking sites.
    input.flags.set(SiteFlags::IN_LOOP, false);
    input.callee_func = &wrapper;
    input.bytes = SIZE_CALLER_CAP + 4_000;
    input.limit = speed_cost.caller_limit(input.bytes);
    input.after = input.bytes - 50;
    assert_eq!(
        speed_cost.evaluate_site(&input).err(),
        Some(InlineDecline::CostRejected),
        "megafunctions above SIZE_CALLER_CAP must stay capped"
    );

    // 6. SizeFirst allows strictly-shrinking trivial pure leaves even in callers above
    // `SIZE_CALLER_CAP` (e.g. `#[track_caller]` `f64::add` helpers in large kernels), while still
    // rejecting growing sites and non-trivial callees past `SIZE_CALLER_CAP`.
    let size_cost = CostModel::new(CostPolicy::SizeFirst, 100_000);
    input.limit = size_cost.caller_limit(input.bytes);
    input.callee_func = &leaf_helper;
    input.flags.set(SiteFlags::TRIVIAL_LEAF, true);
    input.after = input.bytes - 50;
    assert!(
        size_cost.evaluate_site(&input).is_ok(),
        "SizeFirst must accept strictly-shrinking trivial leaf past SIZE_CALLER_CAP"
    );
    input.after = input.bytes + 10;
    assert_eq!(
        size_cost.evaluate_site(&input).err(),
        Some(InlineDecline::CostRejected),
        "SizeFirst must still reject growing trivial leaf past SIZE_CALLER_CAP"
    );
    input.after = input.bytes - 50;
    input.flags.set(SiteFlags::TRIVIAL_LEAF, false);
    assert_eq!(
        size_cost.evaluate_site(&input).err(),
        Some(InlineDecline::CostRejected),
        "SizeFirst must still reject non-trivial shrinking helper past SIZE_CALLER_CAP"
    );
}
