mod bool_untyped;
mod bytes_loop;
mod guarded_byte;
mod tier_a;
mod transmute_bytes;
mod uninit_slice;

use std::num::NonZeroU64;

use mires_jir_ssa::repr::{Carrier, Func, OpKind, RTerm, ValueDef};
use mires_jsast::jsast;
use mires_object::index_vec::IndexVec;
use mires_object::item::{ItemSummary, JsName};
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, Body, BodySemantic, CastKind, ConstTree, DefinitionId, FnBody, ItemId, Signature,
};
use mires_object::jir::types::{
    IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeId, TypeKind,
};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::HeapPlan;
use crate::lower::js::{host, unsize};
use crate::lower::{LowerInput, StrWireRepr};
use crate::opts::Profile;

pub(super) fn mk_desc(id: u128, kind: TypeKind, size: u64) -> TypeDescriptor {
    let tid = TypeId(id);
    let int = match kind {
        TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
        _ => None,
    };
    TypeDescriptor {
        id: tid,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            peeled: tid,
            transparent: None,
            crosses_transparent_union: false,
            byte_element: false,
            shape: match int {
                Some(i) => mires_object::jir::types::JsShape::Int(i),
                None => mires_object::jir::types::JsShape::Plain,
            },
            is_freeze: false,
        },
    }
}

pub(super) fn mk_desc_flex(id: u128, kind: TypeKind, size: u64) -> TypeDescriptor {
    let tid = TypeId(id);
    let int = match &kind {
        TypeKind::Integer { signed, width } => Some(IntFacts {
            signed: *signed,
            width: *width,
        }),
        _ => None,
    };
    TypeDescriptor {
        id: tid,
        name: None,
        kind,
        layout: if size == u64::MAX {
            LayoutFacts::unsized_layout(0, NonZeroU64::MIN)
        } else if size == 0 {
            LayoutFacts::zst()
        } else {
            LayoutFacts::sized(size, NonZeroU64::new(size.clamp(1, 8)).unwrap())
        },
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: tid,
            byte_element: false,
            shape: match int {
                Some(i) => mires_object::jir::types::JsShape::Int(i),
                None => mires_object::jir::types::JsShape::Plain,
            },
            is_freeze: false,
        },
    }
}

pub(super) fn mk_item(local_hash: u64, instantiation: u128) -> ItemId {
    ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash,
        },
        instantiation,
    }
}

pub(super) fn vdef(ty: TypeId) -> ValueDef {
    ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    }
}

pub(super) fn lower_test_func(
    interns: &Interns,
    fn_name: &str,
    func: &Func,
    byte_views: ByteViewPlan,
    heap: &HeapPlan,
    profile: Profile,
) -> String {
    let body = Body::Function(FnBody {
        item: func.item,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: func.sig.clone(),
    });
    let summary = ItemSummary::synthetic_available(JsName::from(fn_name), None);
    let js_name = JsName::new(fn_name.to_owned());
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(profile));
    let items = host::ItemIndex::new();
    let vtables = unsize::VtableIndex::new();
    let _plans_1 = crate::lower::WholeProgramPlans {
        items: &items,
        drop_glue: host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        byte_views,
        heap,
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &js_name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: StrWireRepr::Bytes,
        origin_object: None,
        plans: &_plans_1,
        ascii: None,
    };
    let verified = func
        .clone()
        .into_verified::<crate::jir::repr::AnyStage>(input.table)
        .expect("valid func");
    jsast::stmt_to_string(
        &crate::lower::lower_func_probe(&input, &verified)
            .expect("lower")
            .decl,
    )
}

pub(super) fn assert_node_ok(script: &str) {
    let out = test_node::run(test_node::Node::Stdin(script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

#[test]
fn const_one_and_zero_copy_inline_without_copy_shim_and_respect_per_component_guards() {
    use mires_jir_ssa::repr::FuncBuilder;

    const O: OriginId = OriginId(0);
    let mut interns = Interns::new();
    // Verify an unrelated `"__proto__"` string literal in CGU `interns` does NOT block
    // 1-element copy inlining (fallback uses `__rt._put` for unknown-offset direct slots).
    let _unrelated_proto = interns.intern_str("__proto__");
    let copy_nonoverlap_sym = interns.intern_str("copy_nonoverlapping");
    let copy_sym = interns.intern_str("copy");

    let unit = TypeId(1);
    let i32_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let ptr_const_i32 = TypeId(4);
    let ptr_mut_i32 = TypeId(5);
    let ref_i32 = TypeId(6);
    let ref_mut_i32 = TypeId(7);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
    ));
    let mk_ptr = |id: u128, kind: TypeKind| {
        let mut d = mk_desc(id, kind, 4);
        d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        d
    };
    interns.types.insert(mk_ptr(
        4,
        TypeKind::RawPointer {
            pointee: i32_ty,
            mutable: false,
        },
    ));
    interns.types.insert(mk_ptr(
        5,
        TypeKind::RawPointer {
            pointee: i32_ty,
            mutable: true,
        },
    ));
    interns.types.insert(mk_ptr(
        6,
        TypeKind::Reference {
            pointee: i32_ty,
            mutable: false,
        },
    ));
    interns.types.insert(mk_ptr(
        7,
        TypeKind::Reference {
            pointee: i32_ty,
            mutable: true,
        },
    ));

    let items = host::ItemIndex::new();
    let vtables = unsize::VtableIndex::new();
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSize));

    let build_copy = |sym: mires_object::jir::StrId, count: u128, hash: u64| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            Signature {
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
                arguments: vec![ref_i32, ref_mut_i32],
                result: unit,
            },
        );
        let e = FuncBuilder::ENTRY;
        let src_ref = b.param(ref_i32, O);
        let dst_ref = b.param(ref_mut_i32, O);
        let src = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: src_ref,
                from: ref_i32,
                to: ptr_const_i32,
            },
            ptr_const_i32,
            O,
        );
        let dst = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: dst_ref,
                from: ref_mut_i32,
                to: ptr_mut_i32,
            },
            ptr_mut_i32,
            O,
        );
        let n = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: count,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            usize_ty,
            O,
        );
        let n_copy = b.op(e, OpKind::Copy(n), usize_ty, O);
        b.effect(
            e,
            OpKind::Intrinsic {
                name: sym,
                types: vec![i32_ty],
                fallback: None,
                args: vec![src, dst, n_copy],
                track_caller: CallerLocation::None,
            },
            O,
        );
        b.terminate(e, RTerm::Return(None));
        b.finish()
    };

    let lower_one = |name: &str, func: &Func, byte_views: ByteViewPlan, has_int_to_ptr: bool| {
        let js_name = JsName::new(name.to_owned());
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let dummy_body = Body::Function(FnBody {
            item: func.item,
            signature: func.sig.clone(),
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        // Global heap has non-Rc raw allocs enabled (BlkRegistered), yet our component is
        // pure World1Managed so per-component inlining must still fire.
        let heap =
            HeapPlan::default().with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General);
        let plans = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views,
            heap: &heap,
            has_int_to_ptr,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            body: crate::item::BodyRef::Decoded(&dummy_body),
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            summary: &summary,
            opts: &opts,
            plans: &plans,
            str_repr: crate::lower::StrWireRepr::Bytes,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            ascii: None,
        };
        let verified = func
            .clone()
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
            .expect("func verifies");
        let lowered = crate::lower::lower_func_probe(&input, &verified).expect("lowers");
        jsast::stmt_to_string(&lowered.decl)
    };

    let f_nonoverlap_1 = build_copy(copy_nonoverlap_sym, 1, 1001);
    let js_nonoverlap_1 = lower_one(
        "copy_nonoverlap_1",
        &f_nonoverlap_1,
        ByteViewPlan::ProxyFreeElideScalar,
        false,
    );
    assert!(
        !js_nonoverlap_1.contains("__rt.copy_nonoverlapping("),
        "constant 1-element copy_nonoverlapping must inline without shim:\n{js_nonoverlap_1}"
    );

    let f_overlap_1 = build_copy(copy_sym, 1, 1002);
    let js_overlap_1 = lower_one(
        "copy_overlap_1",
        &f_overlap_1,
        ByteViewPlan::ProxyFreeElideScalar,
        false,
    );
    assert!(
        !js_overlap_1.contains("__rt.copy("),
        "constant 1-element overlapping copy must inline without shim:\n{js_overlap_1}"
    );

    let f_zero = build_copy(copy_nonoverlap_sym, 0, 1003);
    let js_zero = lower_one(
        "copy_zero",
        &f_zero,
        ByteViewPlan::ProxyFreeElideScalar,
        false,
    );
    assert!(
        !js_zero.contains("__rt.copy_nonoverlapping("),
        "constant 0-element copy_nonoverlapping must lower as no-op:\n{js_zero}"
    );

    // Negative: raw byte derefs + int_to_ptr must retain `__rt.copy_nonoverlapping`.
    let js_guard = lower_one(
        "copy_nonoverlap_1_full",
        &f_nonoverlap_1,
        ByteViewPlan::RawByteDerefs,
        true,
    );
    assert!(
        js_guard.contains("__rt.copy_nonoverlapping("),
        "1-element copy must retain shim when byte views / int_to_ptr are active:\n{js_guard}"
    );
}
