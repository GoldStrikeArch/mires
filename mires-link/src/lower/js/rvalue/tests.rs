use super::super::JsCx;
use super::aggregate::is_typed_array_zero_elem;
use super::*;
use mires_jir_ssa::repr::{OpKind, ValueId};
use mires_jsast::jsast::{self, Expr};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::DefinitionId;
use mires_object::jir::semantic::{BinaryOp, CastKind};
use mires_object::jir::types::{
    FieldDescriptor, IntFacts, JsFacts, LayoutFacts, TransparentField, TypeDescriptor,
};
use mires_object::jir::types::{FieldKey, IntWidth, TypeId, TypeKind, TypeTable};

fn scalar_desc(id: u128, kind: TypeKind, size: u64, int: Option<(bool, u32)>) -> TypeDescriptor {
    let tid = TypeId(id);
    TypeDescriptor {
        id: tid,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            peeled: tid,
            transparent: None,
            crosses_transparent_union: false,
            byte_element: matches!(int, Some((_, 8))),
            shape: match int.map(|(signed, bits)| IntFacts {
                signed,
                width: IntWidth::from_bits(bits).unwrap(),
            }) {
                Some(i) => mires_object::jir::types::JsShape::Int(i),
                None => mires_object::jir::types::JsShape::Plain,
            },
            is_freeze: false,
        },
    }
}

fn maybe_uninit_desc(id: u128, inner: TypeId, size: u64, interns: &mut Interns) -> TypeDescriptor {
    let name = interns.intern_str("MaybeUninit");
    let tid = TypeId(id);
    TypeDescriptor {
        id: tid,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: id as u64,
            },
            args: vec![inner],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Union {
                name,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: inner,
                    offset: 0,
                }]),
                opaque: false,
            },
        },
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            peeled: inner,
            transparent: Some(TransparentField {
                field: mires_object::jir::types::FieldIdx(0),
                ty: inner,
            }),
            crosses_transparent_union: true,
            byte_element: size == 1,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    }
}

#[test]
fn typed_array_ctor_unwraps_maybe_uninit_scalars_and_checks_size_and_zero_elem() {
    let mut interns = Interns::default();
    let t_u8 = TypeId(1);
    let t_f64 = TypeId(2);
    let t_bool = TypeId(3);
    let t_mu_u8 = TypeId(4);
    let t_mu_f64 = TypeId(5);
    let t_mu_bool = TypeId(6);
    let t_padded_u8 = TypeId(7);

    let mut table = TypeTable::new();
    table.insert(scalar_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        Some((false, 8)),
    ));
    table.insert(scalar_desc(
        2,
        TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        8,
        None,
    ));
    table.insert(scalar_desc(3, TypeKind::Bool, 1, None));
    table.insert(maybe_uninit_desc(4, t_u8, 1, &mut interns));
    table.insert(maybe_uninit_desc(5, t_f64, 8, &mut interns));
    table.insert(maybe_uninit_desc(6, t_bool, 1, &mut interns));
    table.insert(maybe_uninit_desc(7, t_u8, 2, &mut interns));

    assert_eq!(typed_array_ctor(&table, t_u8), Some(("Uint8Array", false)));
    assert_eq!(
        typed_array_ctor(&table, t_mu_u8),
        Some(("Uint8Array", false))
    );
    assert_eq!(
        typed_array_ctor(&table, t_mu_f64),
        Some(("Float64Array", true))
    );
    assert_eq!(typed_array_ctor(&table, t_mu_bool), None);
    assert_eq!(
        typed_array_ctor(&table, t_padded_u8),
        None,
        "size mismatch between wrapper and peeled scalar must not use TypedArray"
    );

    assert!(is_typed_array_zero_elem(&Expr::Num(0.0), false, false));
    assert!(is_typed_array_zero_elem(&Expr::Num(-0.0), false, false));
    assert!(!is_typed_array_zero_elem(&Expr::Num(-0.0), true, false));
    assert!(is_typed_array_zero_elem(&Expr::Num(0.0), true, false));
    assert!(is_typed_array_zero_elem(&Expr::Undefined, false, true));
    assert!(is_typed_array_zero_elem(&Expr::Undefined, true, true));
    assert!(!is_typed_array_zero_elem(&Expr::Undefined, true, false));
    assert!(is_typed_array_zero_elem(
        &Expr::Unary(jsast::UnOp::Void, Box::new(Expr::Num(0.0))),
        false,
        true
    ));
    assert!(!is_typed_array_zero_elem(&Expr::Num(1.0), false, true));
}

#[test]
fn repeat_and_aggregate_emit_typed_arrays_for_maybe_uninit_and_splats() {
    use crate::lower::js::ItemSummary;
    use crate::lower::plan::Plan;
    use crate::opts::Profile;
    use mires_jir_ssa::repr::{Func, RBlock, RTerm};
    use mires_object::item::JsName;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};

    let mut interns = Interns::default();
    let t_u8 = TypeId(1);
    let t_f64 = TypeId(2);
    let t_bool = TypeId(3);
    let t_mu_u8 = TypeId(4);
    let t_mu_f64 = TypeId(5);
    let t_arr_u8_8 = TypeId(6);
    let t_arr_mu_u8_8 = TypeId(7);
    let t_pair = TypeId(8);

    let mut table = TypeTable::new();
    table.insert(scalar_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        Some((false, 8)),
    ));
    table.insert(scalar_desc(
        2,
        TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        8,
        None,
    ));
    table.insert(scalar_desc(3, TypeKind::Bool, 1, None));
    table.insert(maybe_uninit_desc(4, t_u8, 1, &mut interns));
    table.insert(maybe_uninit_desc(5, t_f64, 8, &mut interns));
    table.insert(scalar_desc(
        6,
        TypeKind::Array {
            element: t_u8,
            length: 8,
        },
        8,
        None,
    ));
    table.insert(scalar_desc(
        7,
        TypeKind::Array {
            element: t_mu_u8,
            length: 8,
        },
        8,
        None,
    ));
    let mut pair_desc = scalar_desc(8, TypeKind::Tuple(vec![t_u8, t_u8]), 2, None);
    pair_desc.js.is_indirect = true;
    pair_desc.js.needs_clone = true;
    table.insert(pair_desc);

    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 99,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: Vec::new(),
            result: t_u8,
            abi: AbiSignature::default(),
        },
        values: IndexVec::new(),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: Vec::new(),
            plain_ops: Vec::new(),
            term: RTerm::Return(None),
        }]),
    };
    let plan = Plan::default();
    let summary = ItemSummary::synthetic_available(JsName::from("f"), None);
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let mut cx = JsCx::new(&func, &plan, &table, &interns, &opts, &summary, None);

    // `[MaybeUninit::<u8>::uninit(); 40]` -> `new Uint8Array(40)` (zero Proxy allocs in itoa).
    let mu_repeat = cx.repeat(t_mu_u8, Expr::Undefined, 40, true);
    assert_eq!(jsast::expr_to_string(&mu_repeat), "new Uint8Array(40)");

    // `[MaybeUninit::<f64>::uninit(); 8]` -> `new Float64Array(8)`.
    let mu_f64_repeat = cx.repeat(t_mu_f64, Expr::Undefined, 8, true);
    assert_eq!(jsast::expr_to_string(&mu_f64_repeat), "new Float64Array(8)");

    // `[0u8; 8]` -> `new Uint8Array(8)` (omits `.fill(0)`).
    let zero_repeat = cx.repeat(t_u8, Expr::Num(0.0), 8, true);
    assert_eq!(jsast::expr_to_string(&zero_repeat), "new Uint8Array(8)");

    // `[b; 8]` -> `new Uint8Array(8).fill(b)`.
    let splat_repeat = cx.repeat(t_u8, jsast::id("b"), 8, false);
    assert_eq!(
        jsast::expr_to_string(&splat_repeat),
        "new Uint8Array(8).fill(b)"
    );

    // `[-0.0f64; 8]` preserves sign bit with `.fill(-0)`.
    let neg_zero_f64 = cx.repeat(t_f64, Expr::Num(-0.0), 8, true);
    assert_eq!(
        jsast::expr_to_string(&neg_zero_f64),
        "new Float64Array(8).fill(-0)"
    );

    // `[false; 8]` stays plain JS Array and emits a packed literal (no `HOLEY_ELEMENTS`).
    let bool_repeat = cx.repeat(t_bool, Expr::Bool(false), 8, true);
    assert_eq!(
        jsast::expr_to_string(&bool_repeat),
        "[false, false, false, false, false, false, false, false]"
    );

    // `count == 0` emits `[]` (preserving non-droppable side effects).
    assert_eq!(
        jsast::expr_to_string(&cx.repeat(t_bool, Expr::Bool(true), 0, true)),
        "[]"
    );
    assert_eq!(
        jsast::expr_to_string(&cx.repeat(t_bool, jsast::call(jsast::id("mk"), vec![]), 0, false)),
        "mk(), []"
    );

    // Non-atomic `count <= 16` binds once to a temp then emits a packed literal.
    let non_atomic = cx.repeat(t_bool, jsast::call(jsast::id("mk"), vec![]), 3, false);
    assert_eq!(
        jsast::expr_to_string(&non_atomic),
        "$t0 = mk(), [$t0, $t0, $t0]"
    );

    // Non-TA `16 < count <= 256` uses `__rt.arr_repeat`; `count > 256` falls back to `new Array`.
    assert_eq!(
        jsast::expr_to_string(&cx.repeat(t_bool, Expr::Bool(false), 32, true)),
        "__rt.arr_repeat(32, false)"
    );
    assert_eq!(
        jsast::expr_to_string(&cx.repeat(t_bool, Expr::Bool(false), 300, true)),
        "new Array(300).fill(false)"
    );

    // `bool as u8` emits branchless `cond | 0` (Int32 `0`/`1`, `cset` in V8 TurboFan).
    let bool_cast = cx
        .int_to_int(t_bool, t_u8, jsast::id("flag"), U32Norm::Unsigned)
        .unwrap();
    assert_eq!(jsast::expr_to_string(&bool_cast), "flag | 0");

    // `needs_clone` repeat: `count == 0` -> `[]`, `count <= 4` -> inline literal, `count > 4` -> `__rt.arr_repeat_fn`.
    let pair_lit = jsast::array(vec![jsast::num(1), jsast::num(2)]);
    assert_eq!(
        jsast::expr_to_string(&cx.repeat(t_pair, pair_lit.clone(), 0, true)),
        "[]"
    );
    assert_eq!(
        jsast::expr_to_string(&cx.repeat(t_pair, pair_lit.clone(), 3, true)),
        "[[1, 2], [1, 2], [1, 2]]"
    );
    assert_eq!(
        jsast::expr_to_string(&cx.repeat(t_pair, pair_lit, 6, true)),
        "__rt.arr_repeat_fn(6, () => [1, 2])"
    );
    let non_const_clone_small =
        jsast::expr_to_string(&cx.repeat(t_pair, jsast::call(jsast::id("mk"), vec![]), 3, false));
    assert!(
        non_const_clone_small.contains("mk()")
            && !non_const_clone_small.contains("Array.from")
            && !non_const_clone_small.contains("=>"),
        "small needs_clone repeat must unroll without closure/Array.from: {non_const_clone_small}"
    );
    let non_const_clone_big =
        jsast::expr_to_string(&cx.repeat(t_pair, jsast::call(jsast::id("mk"), vec![]), 6, false));
    assert!(
        non_const_clone_big.contains("mk()")
            && non_const_clone_big.contains("__rt.arr_repeat_fn(6, () =>"),
        "large needs_clone repeat must use __rt.arr_repeat_fn: {non_const_clone_big}"
    );

    // Aggregate `[b, b, b, b, b, b, b, b]` -> `new Uint8Array(8).fill(b)`.
    let agg_splat = cx
        .aggregate(t_arr_u8_8, 0, None, vec![jsast::id("b"); 8], None)
        .unwrap();
    assert_eq!(
        jsast::expr_to_string(&agg_splat),
        "new Uint8Array(8).fill(b)"
    );

    // Aggregate `[MaybeUninit::uninit(); 8]` -> `new Uint8Array(8)`.
    let agg_mu_uninit = cx
        .aggregate(t_arr_mu_u8_8, 0, None, vec![Expr::Undefined; 8], None)
        .unwrap();
    assert_eq!(jsast::expr_to_string(&agg_mu_uninit), "new Uint8Array(8)");

    // Heterogeneous aggregate stays plain array literal (no double allocation).
    let agg_het = cx
        .aggregate(
            t_arr_u8_8,
            0,
            None,
            (0..8).map(|i| Expr::Num(f64::from(i))).collect(),
            None,
        )
        .unwrap();
    assert_eq!(jsast::expr_to_string(&agg_het), "[0, 1, 2, 3, 4, 5, 6, 7]");
}

#[test]
fn byte_splat_repeat_folds_to_imul_i64_pair_u32_u16_and_executes_in_node() {
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::{host, unsize, ItemSummary};
    use crate::lower::LowerInput;
    use crate::opts::Profile;
    use mires_jir_ssa::repr::{Carrier, Func, Op, RBlock, RTerm, ValueDef};
    use mires_object::item::JsName;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, FnBody, ItemId, Signature,
    };

    let mut interns = Interns::default();
    let t_u8 = TypeId(1);
    let t_u16 = TypeId(2);
    let t_u32 = TypeId(3);
    let t_u64 = TypeId(4);
    let t_arr2 = TypeId(5);
    let t_arr4 = TypeId(6);
    let t_arr8 = TypeId(7);

    interns.types.insert(scalar_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        Some((false, 8)),
    ));
    interns.types.insert(scalar_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W16,
        },
        2,
        Some((false, 16)),
    ));
    interns.types.insert(scalar_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        Some((false, 32)),
    ));
    let mut u64_d = scalar_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W64,
        },
        8,
        Some((false, 64)),
    );
    u64_d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W64,
    });
    interns.types.insert(u64_d);
    for (id, len) in [(5, 2u64), (6, 4u64), (7, 8u64)] {
        let mut d = scalar_desc(
            id,
            TypeKind::Array {
                element: t_u8,
                length: len,
            },
            len,
            None,
        );
        d.js.is_indirect = true;
        interns.types.insert(d);
    }

    let lower_fn = |name: &str, func: &Func| -> String {
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let js_name = JsName::new(name.to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let _plans_1 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_1,
            ascii: None,
        };
        let verified = func
            .clone()
            .into_verified::<crate::jir::repr::AnyStage>(input.table)
            .expect("valid test func");
        jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input, &verified)
                .expect("lower")
                .decl,
        )
    };
    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let mk_op = |result: Option<u32>, kind: OpKind| Op {
        result: result.map(ValueId),
        origin: OriginId(0),
        kind,
    };
    let mk_splat_fn = |hash: u64, arr_ty: TypeId, len: u64, out_ty: TypeId| Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![t_u8],
            result: out_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_u8), vdef(arr_ty), vdef(out_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(
                    Some(1),
                    OpKind::Repeat {
                        v: ValueId(0),
                        count: len,
                    },
                ),
                mk_op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(1),
                        from: arr_ty,
                        to: out_ty,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };

    let js_u64 = lower_fn("splat_u64", &mk_splat_fn(101, t_arr8, 8, t_u64));
    let js_u32 = lower_fn("splat_u32", &mk_splat_fn(102, t_arr4, 4, t_u32));
    let js_u16 = lower_fn("splat_u16", &mk_splat_fn(103, t_arr2, 2, t_u16));
    assert!(
        js_u64.contains("Math.imul") && !js_u64.contains("Uint8Array"),
        "u64 splat must fold to Math.imul without Uint8Array: {js_u64}"
    );
    assert!(
        js_u32.contains("Math.imul") && !js_u32.contains("Uint8Array"),
        "u32 splat must fold to Math.imul without Uint8Array: {js_u32}"
    );
    assert!(
        js_u16.contains("Math.imul") && !js_u16.contains("Uint8Array"),
        "u16 splat must fold to Math.imul without Uint8Array: {js_u16}"
    );

    // Fail-closed: if the `[u8; 8]` repeat escapes (returned directly), Uint8Array is kept!
    let f_escape = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 104,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![t_u8],
            result: t_arr8,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_u8), vdef(t_arr8)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![mk_op(
                Some(1),
                OpKind::Repeat {
                    v: ValueId(0),
                    count: 8,
                },
            )],
            term: RTerm::Return(Some(ValueId(1))),
        }]),
    };
    let js_escape = lower_fn("splat_escape", &f_escape);
    assert!(
        js_escape.contains("new Uint8Array(8).fill("),
        "escaping repeat must keep Uint8Array allocation: {js_escape}"
    );

    let script = format!(
        "{js_u64}\n{js_u32}\n{js_u16}\n\
         for (const x of [0, 1, 0x7f, 0x80, 0xab, 0xff]) {{\n\
           const bx = BigInt(x);\n\
           const exp64 = bx * 0x0101010101010101n;\n\
           if (splat_u64(x) !== exp64) throw new Error('u64 ' + x + ': ' + splat_u64(x));\n\
           const exp32 = (Math.imul(x, 0x01010101) >>> 0);\n\
           if (splat_u32(x) !== exp32) throw new Error('u32 ' + x + ': ' + splat_u32(x));\n\
           const exp16 = x * 0x0101;\n\
           if (splat_u16(x) !== exp16) throw new Error('u16 ' + x + ': ' + splat_u16(x));\n\
         }}\n\
         console.log('OK');\n"
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "MIR regression suite verifying mutated [0u8; 8]/[0u8; 4] repeats and aggregates never fold to constant 0"
)]
fn mutated_byte_repeat_and_aggregate_do_not_fold_as_splat() {
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::{host, unsize, ItemSummary};
    use crate::lower::LowerInput;
    use crate::opts::Profile;
    use mires_jir_ssa::repr::{Carrier, Func, Op, Proj, RBlock, RTerm, Root, ValueDef};
    use mires_object::item::JsName;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, ConstTree, FnBody, ItemId, Signature,
    };

    let mut interns = Interns::default();
    let t_u8 = TypeId(1);
    let t_u32 = TypeId(2);
    let t_u64 = TypeId(3);
    let t_arr4 = TypeId(4);
    let t_arr8 = TypeId(5);
    let t_mut_u8 = TypeId(6);

    interns.types.insert(scalar_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        Some((false, 8)),
    ));
    interns.types.insert(scalar_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        Some((false, 32)),
    ));
    let mut u64_d = scalar_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W64,
        },
        8,
        Some((false, 64)),
    );
    u64_d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W64,
    });
    interns.types.insert(u64_d);
    for (id, len) in [(4, 4u64), (5, 8u64)] {
        let mut d = scalar_desc(
            id,
            TypeKind::Array {
                element: t_u8,
                length: len,
            },
            len,
            None,
        );
        d.js.is_indirect = true;
        interns.types.insert(d);
    }
    let mut ref_u8 = scalar_desc(
        6,
        TypeKind::Reference {
            pointee: t_u8,
            mutable: true,
        },
        4,
        None,
    );
    ref_u8.js.shape =
        mires_object::jir::types::JsShape::Pointer(mires_object::jir::types::PointerForm::Slot);
    interns.types.insert(ref_u8);

    let lower_fn = |name: &str, func: &Func| -> String {
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let js_name = JsName::new(name.to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let _plans_2 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_2,
            ascii: None,
        };
        let verified = func
            .clone()
            .into_verified::<crate::jir::repr::AnyStage>(input.table)
            .expect("valid test func");
        jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input, &verified)
                .expect("lower")
                .decl,
        )
    };
    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let mk_op = |result: Option<u32>, kind: OpKind| Op {
        result: result.map(ValueId),
        origin: OriginId(0),
        kind,
    };

    // 1. MIRES-ECO-001 / 029 / 030: `let mut buf = [0u8; 8]; buf[0] = x; u64::from_ne_bytes(buf)`.
    let mk_mutated_repeat = |hash: u64, arr_ty: TypeId, len: u64, out_ty: TypeId| Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![t_u8],
            result: out_ty,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_u8),     // 0: param x
            vdef(t_u8),     // 1: const 0u8
            vdef(arr_ty),   // 2: [0u8; N]
            vdef(t_mut_u8), // 3: &mut buf[0]
            vdef(arr_ty),   // 4: Move(buf)
            vdef(out_ty),   // 5: transmute(buf)
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(
                    Some(1),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: mires_object::jir::types::IntWidth::W8,
                    }),
                ),
                mk_op(
                    Some(2),
                    OpKind::Repeat {
                        v: ValueId(1),
                        count: len,
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(2)),
                        path: vec![Proj::ConstantIndex {
                            offset: 0,
                            min_length: len,
                            from_end: false,
                        }],
                        mutable: true,
                    },
                ),
                mk_op(
                    None,
                    OpKind::StoreThrough {
                        ptr: ValueId(3),
                        v: ValueId(0),
                    },
                ),
                mk_op(Some(4), OpKind::Move(ValueId(2))),
                mk_op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(4),
                        from: arr_ty,
                        to: out_ty,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(5))),
        }]),
    };

    // 2. Mutation through a `Move` alias: `m = Move(buf); m[0] = x; c = Copy(m); transmute(c)`.
    let f_move_alias = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 203,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![t_u8],
            result: t_u64,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_u8),     // 0: param x
            vdef(t_u8),     // 1: const 0u8
            vdef(t_arr8),   // 2: [0u8; 8]
            vdef(t_arr8),   // 3: Move(2)
            vdef(t_mut_u8), // 4: &mut v3[0]
            vdef(t_arr8),   // 5: Copy(3)
            vdef(t_u64),    // 6: transmute(5)
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(
                    Some(1),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: mires_object::jir::types::IntWidth::W8,
                    }),
                ),
                mk_op(
                    Some(2),
                    OpKind::Repeat {
                        v: ValueId(1),
                        count: 8,
                    },
                ),
                mk_op(Some(3), OpKind::Move(ValueId(2))),
                mk_op(
                    Some(4),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(3)),
                        path: vec![Proj::ConstantIndex {
                            offset: 0,
                            min_length: 8,
                            from_end: false,
                        }],
                        mutable: true,
                    },
                ),
                mk_op(
                    None,
                    OpKind::StoreThrough {
                        ptr: ValueId(4),
                        v: ValueId(0),
                    },
                ),
                mk_op(Some(5), OpKind::Copy(ValueId(3))),
                mk_op(
                    Some(6),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(5),
                        from: t_arr8,
                        to: t_u64,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(6))),
        }]),
    };

    // 3. Homogeneous `Aggregate([0; 8])` mutated before `Transmute` to `u64`.
    let f_mutated_agg = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 204,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![t_u8],
            result: t_u64,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_u8),     // 0: param x
            vdef(t_u8),     // 1: const 0u8
            vdef(t_arr8),   // 2: [0,0,0,0,0,0,0,0]
            vdef(t_mut_u8), // 3: &mut v2[0]
            vdef(t_u64),    // 4: transmute(2)
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(
                    Some(1),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: mires_object::jir::types::IntWidth::W8,
                    }),
                ),
                mk_op(
                    Some(2),
                    OpKind::Aggregate {
                        ty: t_arr8,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(1); 8],
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(2)),
                        path: vec![Proj::ConstantIndex {
                            offset: 0,
                            min_length: 8,
                            from_end: false,
                        }],
                        mutable: true,
                    },
                ),
                mk_op(
                    None,
                    OpKind::StoreThrough {
                        ptr: ValueId(3),
                        v: ValueId(0),
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(2),
                        from: t_arr8,
                        to: t_u64,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };

    let js_u64 = lower_fn("mut_u64", &mk_mutated_repeat(201, t_arr8, 8, t_u64));
    let js_u32 = lower_fn("mut_u32", &mk_mutated_repeat(202, t_arr4, 4, t_u32));
    let js_alias = lower_fn("mut_alias_u64", &f_move_alias);
    let js_agg = lower_fn("mut_agg_u64", &f_mutated_agg);

    let script = format!(
        "{js_u64}\n{js_u32}\n{js_alias}\n{js_agg}\n\
         for (const x of [0, 1, 42, 0x7f, 0x80, 0xff]) {{\n\
           if (mut_u64(x) !== BigInt(x)) throw new Error('mut_u64(' + x + ')=' + mut_u64(x));\n\
           if (mut_u32(x) !== x) throw new Error('mut_u32(' + x + ')=' + mut_u32(x));\n\
           if (mut_alias_u64(x) !== BigInt(x)) throw new Error('mut_alias_u64(' + x + ')=' + mut_alias_u64(x));\n\
           if (mut_agg_u64(x) !== BigInt(x)) throw new Error('mut_agg_u64(' + x + ')=' + mut_agg_u64(x));\n\
         }}\n\
         console.log('OK');\n"
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "mutated byte splat regression failed:\n{}\n{}\nJS:\n{js_u64}\n{js_u32}\n{js_alias}\n{js_agg}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

#[test]
fn u8_const_div_rem_uses_exact_multiply_shift() {
    use crate::analysis::byte_views::ByteViewPlan;
    use crate::lower::js::{host, unsize, ItemSummary};
    use crate::lower::LowerInput;
    use crate::opts::Profile;
    use mires_jir_ssa::repr::{Carrier, Func, Op, RBlock, RTerm, ValueDef};
    use mires_object::item::JsName;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{
        AbiSignature, Body, BodySemantic, ConstTree, FnBody, ItemId, Signature,
    };

    let mut interns = Interns::default();
    let t_u8 = TypeId(1);
    interns.types.insert(scalar_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        Some((false, 8)),
    ));

    let lower_fn = |name: &str, func: &Func| -> String {
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let js_name = JsName::new(name.to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let _plans_3 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_3,
            ascii: None,
        };
        let verified = func
            .clone()
            .into_verified::<crate::jir::repr::AnyStage>(input.table)
            .expect("valid test func");
        jsast::stmt_to_string(
            &crate::lower::lower_func_probe(&input, &verified)
                .expect("lower")
                .decl,
        )
    };
    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let mk_op = |result: Option<u32>, kind: OpKind| Op {
        result: result.map(ValueId),
        origin: OriginId(0),
        kind,
    };
    let make_fn = |hash: u64, op: BinaryOp, divisor: u8| Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![t_u8],
            result: t_u8,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_u8), vdef(t_u8), vdef(t_u8)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(
                    Some(1),
                    OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(divisor),
                        width: mires_object::jir::types::IntWidth::W8,
                    }),
                ),
                mk_op(
                    Some(2),
                    OpKind::Binary {
                        op,
                        l: ValueId(0),
                        r: ValueId(1),
                        ty: t_u8,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };

    let js_div = lower_fn("div10", &make_fn(101, BinaryOp::Div, 10));
    let js_rem = lower_fn("rem10", &make_fn(102, BinaryOp::Rem, 10));
    assert!(
        js_div.contains("6554") && js_div.contains(">>> 16") && !js_div.contains(" / "),
        "expected u8 / 10 to lower via multiply-shift (x * 6554 >>> 16):\n{js_div}"
    );
    assert!(
        js_rem.contains("6554") && js_rem.contains(">>> 16") && !js_rem.contains(" % "),
        "expected u8 % 10 to lower via multiply-shift:\n{js_rem}"
    );

    // Exhaustive verification of the Granlund-Montgomery formula across all u8 x and c in 3..=255.
    for c in 3u32..=255 {
        let m = 65536u32.div_ceil(c);
        for x in 0u32..=255 {
            let q = (x * m) >> 16;
            let r = x - q * c;
            assert_eq!(q, x / c, "div mismatch for {x} / {c}");
            assert_eq!(r, x % c, "rem mismatch for {x} % {c}");
        }
    }
}

#[test]
fn empty_slice_fatten_eliminates_fallback_and_hoists_shared_const() {
    use crate::lower::js::{host, ItemSummary, Plan};
    use crate::opts::Profile;
    use mires_jir_ssa::repr::{Func, RBlock, RTerm};
    use mires_object::item::JsName;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};

    let interns = Interns::default();
    let t_u8 = TypeId(1);
    let t_arr0 = TypeId(2);
    let t_slice_u8 = TypeId(3);
    let t_over = TypeId(4);
    let t_arr0_over = TypeId(5);
    let t_slice_over = TypeId(6);
    let t_zst = TypeId(7);
    let t_arr0_zst = TypeId(8);
    let t_slice_zst = TypeId(9);

    let mut table = TypeTable::new();
    table.insert(scalar_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        Some((false, 8)),
    ));
    table.insert(scalar_desc(
        2,
        TypeKind::Array {
            element: t_u8,
            length: 0,
        },
        0,
        None,
    ));
    table.insert(scalar_desc(3, TypeKind::Slice(t_u8), 0, None));
    let mut over = scalar_desc(4, TypeKind::Tuple(Vec::new()), 0, None);
    over.layout = LayoutFacts::sized(0, std::num::NonZeroU64::new(32).unwrap());
    table.insert(over);
    table.insert(scalar_desc(
        5,
        TypeKind::Array {
            element: t_over,
            length: 0,
        },
        0,
        None,
    ));
    table.insert(scalar_desc(6, TypeKind::Slice(t_over), 0, None));
    let mut zst = scalar_desc(7, TypeKind::Tuple(Vec::new()), 0, None);
    zst.layout = LayoutFacts::zst();
    table.insert(zst);
    table.insert(scalar_desc(
        8,
        TypeKind::Array {
            element: t_zst,
            length: 0,
        },
        0,
        None,
    ));
    table.insert(scalar_desc(9, TypeKind::Slice(t_zst), 0, None));

    let item_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 201,
        },
        instantiation: 1,
    };
    let func = Func {
        item: item_id,
        sig: Signature {
            arguments: Vec::new(),
            result: t_u8,
            abi: AbiSignature::default(),
        },
        values: IndexVec::new(),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: Vec::new(),
            plain_ops: Vec::new(),
            term: RTerm::Return(None),
        }]),
    };
    let plan = Plan::default();
    let summary = ItemSummary::synthetic_available(JsName::from("f"), None);
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));

    // Non-linked mode: eliminates `[] || []` redundant fallback.
    let mut cx = JsCx::new(&func, &plan, &table, &interns, &opts, &summary, None);
    assert_eq!(
        jsast::expr_to_string(
            &cx.fatten(jsast::array(Vec::new()), t_arr0, t_slice_u8, false)
                .unwrap()
        ),
        "{ $b: [], $o: 0, $l: 0 }"
    );
    assert_eq!(
        jsast::expr_to_string(
            &cx.fatten(Expr::Undefined, t_arr0, t_slice_u8, false)
                .unwrap()
        ),
        "{ $b: [], $o: 0, $l: 0 }"
    );
    assert_eq!(
        jsast::expr_to_string(
            &cx.fatten(jsast::id("p"), t_arr0, t_slice_u8, false)
                .unwrap()
        ),
        "__rt.unwindow_slice(p, 0)"
    );
    assert_eq!(
        jsast::expr_to_string(
            &cx.fatten(jsast::id("p"), t_arr0_zst, t_slice_zst, false)
                .unwrap()
        ),
        "{ $b: p || [], $o: 0, $l: 0 }"
    );

    // Linked optimized mode: hoists shared `$es_esl` / `$es_ebuf` when `align <= 16`.
    let mut items = host::ItemIndex::new();
    items.insert(
        item_id,
        host::ItemEntry {
            name: "f".to_owned(),
            params: Some(0),
            result: Some(t_u8),
            arguments: Vec::new(),
            caller_location: false,
            caller_location_def: None,
            is_core: false,
            is_zst_closure_receiver: false,
            standard: None,
        },
    );
    let _plans_1 = crate::lower::WholeProgramPlans {
        items: &items,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx_linked = JsCx::for_test(
        &func,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_1,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    assert_eq!(
        jsast::expr_to_string(
            &cx_linked
                .fatten(jsast::array(Vec::new()), t_arr0, t_slice_u8, false)
                .unwrap()
        ),
        "$es_esl"
    );
    assert_eq!(
        jsast::expr_to_string(
            &cx_linked
                .fatten(jsast::id("p"), t_arr0, t_slice_u8, false)
                .unwrap()
        ),
        "__rt.unwindow_slice(p, 0)"
    );
    assert_eq!(
        jsast::expr_to_string(
            &cx_linked
                .fatten(jsast::id("p"), t_arr0_zst, t_slice_zst, false)
                .unwrap()
        ),
        "{ $b: p || $es_ebuf, $o: 0, $l: 0 }"
    );
    assert!(cx_linked.state.hoisted_consts.contains_key("$es_esl"));
    assert!(cx_linked.state.hoisted_consts.contains_key("$es_ebuf"));
    // Overaligned empty slice (align = 32 > 16) must not share `$es_esl`.
    assert_eq!(
        jsast::expr_to_string(
            &cx_linked
                .fatten(jsast::array(Vec::new()), t_arr0_over, t_slice_over, false)
                .unwrap()
        ),
        "{ $b: [], $o: 0, $l: 0 }"
    );
}

#[test]
fn u128_shift_folds_const_amount_and_omits_redundant_shr_mask() {
    use crate::lower::js::{ItemSummary, Plan};
    use crate::opts::{EcmaTarget, Opts, Profile};
    use mires_jir_ssa::repr::{Func, RBlock, RTerm};
    use mires_object::item::JsName;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};

    let interns = Interns::default();
    let t_u32 = TypeId(1);
    let t_u128 = TypeId(2);
    let t_i128 = TypeId(3);
    let mut table = TypeTable::new();
    table.insert(scalar_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        Some((false, 32)),
    ));
    for (id, signed) in [(2, false), (3, true)] {
        let mut d = scalar_desc(
            id,
            TypeKind::Integer {
                signed,
                width: mires_object::jir::types::IntWidth::W128,
            },
            16,
            None,
        );
        d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
            signed,
            width: mires_object::jir::types::IntWidth::W128,
        });
        table.insert(d);
    }
    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 202,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: Vec::new(),
            result: t_u32,
            abi: AbiSignature::default(),
        },
        values: IndexVec::new(),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: Vec::new(),
            plain_ops: Vec::new(),
            term: RTerm::Return(None),
        }]),
    };
    let plan = Plan::default();
    let summary = ItemSummary::synthetic_available(JsName::from("f"), None);
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let mut cx = JsCx::new(&func, &plan, &table, &interns, &opts, &summary, None);

    let mk_shift = |op: BinaryOp, ty: TypeId, rhs: Expr| BinaryArgs {
        op,
        ty,
        rhs_ty: t_u32,
        result_ty: ty,
        lhs: jsast::id("a"),
        rhs,
        lhs_val: None,
        rhs_val: None,
        norm: U32Norm::Unsigned,
    };
    let u128_shr_const = cx
        .binary(mk_shift(BinaryOp::Shr, t_u128, jsast::num(64)))
        .unwrap();
    assert_eq!(jsast::expr_to_string(&u128_shr_const), "a >> 64n");
    assert_eq!(
        jsast::expr_to_string_styled_for_target(
            &u128_shr_const,
            jsast::Style::Readable,
            EcmaTarget::Es2018
        ),
        "a >> BigInt(\"64\")"
    );
    let i128_shr_const = cx
        .binary(mk_shift(BinaryOp::Shr, t_i128, jsast::num(64)))
        .unwrap();
    assert_eq!(
        jsast::expr_to_string(&i128_shr_const),
        "BigInt.asIntN(128, a >> 64n)"
    );
    let u128_shl_const = cx
        .binary(mk_shift(BinaryOp::Shl, t_u128, jsast::num(64)))
        .unwrap();
    assert_eq!(
        jsast::expr_to_string(&u128_shl_const),
        "BigInt.asUintN(128, a << 64n)"
    );
    let u128_shr_dyn = cx
        .binary(mk_shift(BinaryOp::Shr, t_u128, jsast::id("s")))
        .unwrap();
    assert_eq!(
        jsast::expr_to_string(&u128_shr_dyn),
        "a >> (BigInt(s) & 127n)"
    );

    let dev_opts = Opts::default();
    let mut cx_dev = JsCx::new(&func, &plan, &table, &interns, &dev_opts, &summary, None);
    let dev_u128_shr = cx_dev
        .binary(mk_shift(BinaryOp::Shr, t_u128, jsast::num(64)))
        .unwrap();
    assert_eq!(
        jsast::expr_to_string(&dev_u128_shr),
        "BigInt.asUintN(128, a >> (BigInt(64) & 127n))"
    );
}

#[test]
fn bigint_lossless_widening_cast_elides_mask_but_keeps_signed_to_unsigned_and_narrowing() {
    use crate::lower::js::{ItemSummary, Plan};
    use crate::opts::Profile;
    use mires_jir_ssa::repr::{Func, RBlock, RTerm};
    use mires_object::item::JsName;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};

    let interns = Interns::default();
    let t_u64 = TypeId(1);
    let t_i64 = TypeId(2);
    let t_u128 = TypeId(3);
    let t_i128 = TypeId(4);
    let t_u8 = TypeId(5);
    let t_u32 = TypeId(6);
    let t_i32 = TypeId(7);
    let mut table = TypeTable::new();
    for (id, signed, width, size) in [
        (1, false, IntWidth::W64, 8),
        (2, true, IntWidth::W64, 8),
        (3, false, IntWidth::W128, 16),
        (4, true, IntWidth::W128, 16),
        (5, false, IntWidth::W8, 1),
        (6, false, IntWidth::W32, 4),
        (7, true, IntWidth::W32, 4),
    ] {
        let mut d = scalar_desc(id, TypeKind::Integer { signed, width }, size, None);
        d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts { signed, width });
        table.insert(d);
    }
    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 203,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: Vec::new(),
            result: t_u64,
            abi: AbiSignature::default(),
        },
        values: IndexVec::new(),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: Vec::new(),
            plain_ops: Vec::new(),
            term: RTerm::Return(None),
        }]),
    };
    let plan = Plan::default();
    let summary = ItemSummary::synthetic_available(JsName::from("f"), None);
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let mut cx = JsCx::new(&func, &plan, &table, &interns, &opts, &summary, None);

    let cast = |cx: &mut JsCx<'_>, from: TypeId, to: TypeId| {
        jsast::expr_to_string(
            &cx.cast(CastKind::IntToInt, from, to, jsast::id("a"))
                .unwrap(),
        )
    };
    // Strictly lossless BigInt widenings elide redundant BigInt.asUintN/asIntN wrappers.
    assert_eq!(cast(&mut cx, t_u64, t_u128), "a");
    assert_eq!(cast(&mut cx, t_i64, t_i128), "a");
    assert_eq!(cast(&mut cx, t_u64, t_i128), "a");
    // Signed-to-unsigned widening MUST NOT elide: negative i64 wraps modulo 2^128.
    assert_eq!(cast(&mut cx, t_i64, t_u128), "BigInt.asUintN(128, a)");
    // Narrowing and same-width sign flips MUST keep wrapping masks.
    assert_eq!(cast(&mut cx, t_u128, t_u64), "BigInt.asUintN(64, a)");
    assert_eq!(cast(&mut cx, t_i128, t_i64), "BigInt.asIntN(64, a)");
    assert_eq!(cast(&mut cx, t_u64, t_i64), "BigInt.asIntN(64, a)");
    assert_eq!(cast(&mut cx, t_i64, t_u64), "BigInt.asUintN(64, a)");
    // Lossless Number -> BigInt widenings drop redundant BigInt.asUintN/asIntN wrappers while
    // keeping signed-to-unsigned wrap semantics exact.
    assert_eq!(cast(&mut cx, t_u8, t_u128), "BigInt(a >>> 0)");
    assert_eq!(cast(&mut cx, t_u32, t_u128), "BigInt(a >>> 0)");
    assert_eq!(cast(&mut cx, t_u32, t_i64), "BigInt(a >>> 0)");
    assert_eq!(cast(&mut cx, t_i32, t_i128), "BigInt(a | 0)");
    assert_eq!(
        cast(&mut cx, t_i32, t_u128),
        "BigInt.asUintN(128, BigInt(a))"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "fixture constructing nested PodFlat structs and checking offset-ordered lowering"
)]
fn pod_flat_aggregate_respects_offsets_and_field_order() {
    use crate::lower::js::{ItemSummary, Plan};
    use crate::opts::Opts;
    use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};
    use mires_jir_ssa::repr::{Func, RBlock, RTerm};
    use mires_object::item::JsName;
    use mires_object::jir::semantic::{AbiSignature, ItemId, Signature};
    use std::collections::BTreeMap;

    let mut interns = Interns::default();
    let f_hi = interns.intern_str("hi");
    let f_lo = interns.intern_str("lo");
    let f_head = interns.intern_str("head");
    let f_tail = interns.intern_str("tail");
    let s_pair = interns.intern_str("Pair");
    let s_outer = interns.intern_str("Outer");

    let t_u8 = TypeId(1);
    let t_arr4 = TypeId(2);
    let t_pair = TypeId(3);
    let t_outer = TypeId(4);
    let mut table = TypeTable::new();
    table.insert(scalar_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        Some((false, 8)),
    ));
    table.insert(TypeDescriptor {
        id: t_arr4,
        name: None,
        kind: TypeKind::Array {
            element: t_u8,
            length: 4,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            peeled: t_arr4,
            transparent: None,
            crosses_transparent_union: false,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    let pair_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(f_hi),
            ty: t_u8,
            offset: 1,
        },
        FieldDescriptor {
            key: FieldKey::Name(f_lo),
            ty: t_u8,
            offset: 0,
        },
    ];
    table.insert(TypeDescriptor {
        id: t_pair,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 301,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_pair,
                fields: mires_object::index_vec::IndexVec::from(pair_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(2, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            peeled: t_pair,
            transparent: None,
            crosses_transparent_union: false,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    let outer_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(f_head),
            ty: t_pair,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(f_tail),
            ty: t_arr4,
            offset: 2,
        },
    ];
    table.insert(TypeDescriptor {
        id: t_outer,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 302,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_outer,
                fields: mires_object::index_vec::IndexVec::from(outer_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(6, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            peeled: t_outer,
            transparent: None,
            crosses_transparent_union: false,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });

    let mut layouts = BTreeMap::new();
    layouts.insert(
        t_pair,
        PodFlatLayout {
            elem: PodFlatElem::U8,
            len: 2,
            depth: 1,
            fields: vec![
                PodFlatFieldKind::ByteLeaf { offset: 1 },
                PodFlatFieldKind::ByteLeaf { offset: 0 },
            ],
            nested_pod_flat: Vec::new(),
        },
    );
    layouts.insert(
        t_outer,
        PodFlatLayout {
            elem: PodFlatElem::U8,
            len: 6,
            depth: 2,
            fields: vec![
                PodFlatFieldKind::SubBytes {
                    offset: 0,
                    len: 2,
                    ty: t_pair,
                },
                PodFlatFieldKind::SubBytes {
                    offset: 2,
                    len: 4,
                    ty: t_arr4,
                },
            ],
            nested_pod_flat: vec![t_pair],
        },
    );
    let pod_flat = PodFlatPlan::from_layouts(layouts);

    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 303,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: Vec::new(),
            result: t_u8,
            abi: AbiSignature::default(),
        },
        values: IndexVec::new(),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: Vec::new(),
            plain_ops: Vec::new(),
            term: RTerm::Return(None),
        }]),
    };
    let plan = Plan::default();
    let summary = ItemSummary::synthetic_available(JsName::from("f"), None);
    let opts = Opts::default();
    let _plans_2 = crate::lower::WholeProgramPlans {
        pod_flat: Some(&pod_flat),
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &func,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_2,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );

    // Pure idents with permuted offsets place `lo` at index 0 and `hi` at index 1.
    let pair_pure = cx
        .aggregate(
            t_pair,
            0,
            None,
            vec![jsast::id("hi"), jsast::id("lo")],
            None,
        )
        .unwrap();
    assert_eq!(
        jsast::expr_to_string(&pair_pure),
        "new Uint8Array([lo, hi])"
    );

    // Effectful fields with permuted offsets preserve declaration evaluation order (`f1()` before `f2()`).
    let pair_eff = cx
        .aggregate(
            t_pair,
            0,
            None,
            vec![
                jsast::call(jsast::id("f1"), Vec::new()),
                jsast::call(jsast::id("f2"), Vec::new()),
            ],
            None,
        )
        .unwrap();
    let eff_js = jsast::expr_to_string(&pair_eff);
    let pos1 = eff_js.find("f1()").expect("f1() present");
    let pos2 = eff_js.find("f2()").expect("f2() present");
    assert!(
        pos1 < pos2,
        "effectful fields must evaluate in declaration order: {eff_js}"
    );
    assert!(
        eff_js.contains("new Uint8Array("),
        "must construct Uint8Array: {eff_js}"
    );

    // Nested SubBytes struct constructs a flat `new Uint8Array(6)` and fills with `.set(...)`.
    let outer_agg = cx
        .aggregate(
            t_outer,
            0,
            None,
            vec![jsast::id("hd"), jsast::id("tl")],
            None,
        )
        .unwrap();
    let outer_js = jsast::expr_to_string(&outer_agg);
    assert!(outer_js.contains("new Uint8Array(6)"), "{outer_js}");
    assert!(outer_js.contains(".set(hd)"), "{outer_js}");
    assert!(outer_js.contains(".set(tl, 2)"), "{outer_js}");
    assert!(!outer_js.contains("head:"), "{outer_js}");
}

#[test]
fn int32_only_allows_store_through_into_local_u32_typed_array_and_rejects_short_plain_array() {
    use std::collections::BTreeMap;

    use mires_jir_ssa::repr::{
        Carrier, Func, Op, OpKind, Proj, RBlock, RTerm, Root, ValueDef, ValueId,
    };
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, BinaryOp, ConstTree, ItemId, Signature};
    use mires_object::jir::types::{IntFacts, IntWidth, LayoutFacts, PointerForm};

    let base_js = |id: TypeId| JsFacts {
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled: id,
        byte_element: false,
        shape: mires_object::jir::types::JsShape::Plain,
        is_freeze: false,
    };

    let mut table = TypeTable::new();
    let t_u32 = TypeId(1);
    let t_arr16 = TypeId(2);
    let t_arr4 = TypeId(3);
    let t_ref_u32 = TypeId(4);
    let align4 = std::num::NonZeroU64::new(4).unwrap();
    table.insert(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..base_js(t_u32)
        },
    });
    for (id, len) in [(t_arr16, 16u64), (t_arr4, 4u64)] {
        table.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Array {
                element: t_u32,
                length: len,
            },
            layout: LayoutFacts::sized(len * 4, align4),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..base_js(id)
            },
        });
    }
    table.insert(TypeDescriptor {
        id: t_ref_u32,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_u32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
            ..base_js(t_ref_u32)
        },
    });

    let build = |arr_ty: TypeId| Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 500,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![t_u32, t_u32],
            result: t_u32,
            abi: AbiSignature::default(),
        },
        values: IndexVec::from(vec![
            ValueDef {
                ty: t_u32,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            }, // v0: a
            ValueDef {
                ty: t_u32,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            }, // v1: b
            ValueDef {
                ty: t_u32,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            }, // v2: 0
            ValueDef {
                ty: arr_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            }, // v3: [0u32; N]
            ValueDef {
                ty: t_u32,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            }, // v4: a + b
            ValueDef {
                ty: t_ref_u32,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            }, // v5: &mut arr[0]
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                Op {
                    result: Some(ValueId(2)),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                },
                Op {
                    result: Some(ValueId(3)),
                    origin: OriginId(0),
                    kind: OpKind::Repeat {
                        v: ValueId(2),
                        count: if arr_ty == t_arr16 { 16 } else { 4 },
                    },
                },
                Op {
                    result: Some(ValueId(4)),
                    origin: OriginId(0),
                    kind: OpKind::Binary {
                        op: BinaryOp::Add,
                        l: ValueId(0),
                        r: ValueId(1),
                        ty: t_u32,
                    },
                },
                Op {
                    result: Some(ValueId(5)),
                    origin: OriginId(0),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(3)),
                        path: vec![Proj::ConstantIndex {
                            offset: 0,
                            min_length: 1,
                            from_end: false,
                        }],
                        mutable: true,
                    },
                },
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::StoreThrough {
                        ptr: ValueId(5),
                        v: ValueId(4),
                    },
                },
            ],
            term: RTerm::Return(Some(ValueId(0))),
        }]),
    };

    let interns = Interns::new();
    let empty_pairs = BTreeMap::new();
    let f16 = build(t_arr16);
    let i32_opt = super::int32_only_values(&f16, &table, &interns, &empty_pairs, true);
    assert!(
        i32_opt[ValueId(4)],
        "Add stored exclusively into local Uint32Array([u32; 16]) should stay int32_only"
    );
    let i32_unopt = super::int32_only_values(&f16, &table, &interns, &empty_pairs, false);
    assert!(
        !i32_unopt[ValueId(4)],
        "unoptimized mode must not assume Uint32Array backing"
    );
    let f4 = build(t_arr4);
    let i32_short = super::int32_only_values(&f4, &table, &interns, &empty_pairs, true);
    assert!(
        !i32_short[ValueId(4)],
        "short [u32; 4] plain JS Array must NOT elide >>> 0"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end SSA fixture test exercising Rules 1, 2, 3 and Phase 4C Int32Array promotion together"
)]
fn u32_repr_word32_rules_and_local_int32_array_promotion() {
    use super::super::word32::U32Repr;
    use mires_jir_ssa::repr::{
        BlockTarget, Carrier, Func, Op, OpKind, Proj, RBlock, RBlockId, RTerm, Root, SwitchCase,
        ValueDef, ValueId,
    };
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::OriginId;
    use mires_object::jir::semantic::{AbiSignature, BinaryOp, ConstTree, ItemId, Signature};
    use mires_object::jir::types::{
        IntFacts, IntWidth, LayoutFacts, PointerForm, TypeDescriptor, TypeId, TypeKind, TypeTable,
    };
    use std::collections::{BTreeMap, BTreeSet};

    let base_js = |id: TypeId| JsFacts {
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled: id,
        byte_element: false,
        shape: mires_object::jir::types::JsShape::Plain,
        is_freeze: false,
    };
    let align1 = std::num::NonZeroU64::new(1).unwrap();
    let align4 = std::num::NonZeroU64::new(4).unwrap();

    let mut table = TypeTable::new();
    let t_u32 = TypeId(1);
    let t_bool = TypeId(2);
    let t_arr16 = TypeId(3);
    let t_ref_u32 = TypeId(4);
    let t_mut_u32 = TypeId(5);
    table.insert(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..base_js(t_u32)
        },
    });
    table.insert(TypeDescriptor {
        id: t_bool,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, align1),
        js: base_js(t_bool),
    });
    table.insert(TypeDescriptor {
        id: t_arr16,
        name: None,
        kind: TypeKind::Array {
            element: t_u32,
            length: 16,
        },
        layout: LayoutFacts::sized(64, align4),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..base_js(t_arr16)
        },
    });
    table.insert(TypeDescriptor {
        id: t_ref_u32,
        name: None,
        kind: TypeKind::Reference {
            mutable: false,
            pointee: t_u32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
            ..base_js(t_ref_u32)
        },
    });
    table.insert(TypeDescriptor {
        id: t_mut_u32,
        name: None,
        kind: TypeKind::Reference {
            mutable: true,
            pointee: t_u32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
            ..base_js(t_mut_u32)
        },
    });

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let mk_item = |hash: u64| ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: hash,
        },
        instantiation: 0,
    };

    // 1. Rule 3: Straight-line unsigned underflow guard `a - b < 259` must keep `a - b` as
    //    canonical `Uint32` (so JS emits `(a - b) >>> 0 < 259`, never negative!).
    let f_underflow = Func {
        item: mk_item(501),
        sig: Signature {
            arguments: vec![t_u32, t_u32],
            result: t_bool,
            abi: AbiSignature::default(),
        },
        values: IndexVec::from(vec![
            vdef(t_u32),  // v0: a
            vdef(t_u32),  // v1: b
            vdef(t_u32),  // v2: a - b
            vdef(t_u32),  // v3: const 259
            vdef(t_bool), // v4: v2 < v3
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                Op {
                    result: Some(ValueId(2)),
                    origin: OriginId(0),
                    kind: OpKind::Binary {
                        op: BinaryOp::Sub,
                        l: ValueId(0),
                        r: ValueId(1),
                        ty: t_u32,
                    },
                },
                Op {
                    result: Some(ValueId(3)),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: 259,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                },
                Op {
                    result: Some(ValueId(4)),
                    origin: OriginId(0),
                    kind: OpKind::Binary {
                        op: BinaryOp::Lt,
                        l: ValueId(2),
                        r: ValueId(3),
                        ty: t_u32,
                    },
                },
            ],
            term: RTerm::Return(Some(ValueId(4))),
        }]),
    };

    // 2. Phase 4C + Rule 1: Non-escaping local `[0u32; 16]` with write + read + bitwise XOR
    //    promotes to `Int32Array` and keeps read in `Word32`.
    let f_local_arr = Func {
        item: mk_item(502),
        sig: Signature {
            arguments: vec![t_u32],
            result: t_u32,
            abi: AbiSignature::default(),
        },
        values: IndexVec::from(vec![
            vdef(t_u32),     // v0: param
            vdef(t_u32),     // v1: const 0
            vdef(t_arr16),   // v2: [0u32; 16]
            vdef(t_mut_u32), // v3: &mut v2[0]
            vdef(t_ref_u32), // v4: &v2[0]
            vdef(t_u32),     // v5: *v4 (read -> Word32!)
            vdef(t_u32),     // v6: v5 ^ v0 (returned -> Uint32)
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                },
                Op {
                    result: Some(ValueId(2)),
                    origin: OriginId(0),
                    kind: OpKind::Repeat {
                        v: ValueId(1),
                        count: 16,
                    },
                },
                Op {
                    result: Some(ValueId(3)),
                    origin: OriginId(0),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(2)),
                        path: vec![Proj::ConstantIndex {
                            offset: 0,
                            min_length: 1,
                            from_end: false,
                        }],
                        mutable: true,
                    },
                },
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::StoreThrough {
                        ptr: ValueId(3),
                        v: ValueId(0),
                    },
                },
                Op {
                    result: Some(ValueId(4)),
                    origin: OriginId(0),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(2)),
                        path: vec![Proj::ConstantIndex {
                            offset: 0,
                            min_length: 1,
                            from_end: false,
                        }],
                        mutable: false,
                    },
                },
                Op {
                    result: Some(ValueId(5)),
                    origin: OriginId(0),
                    kind: OpKind::Deref(ValueId(4)),
                },
                Op {
                    result: Some(ValueId(6)),
                    origin: OriginId(0),
                    kind: OpKind::Binary {
                        op: BinaryOp::BitXor,
                        l: ValueId(5),
                        r: ValueId(0),
                        ty: t_u32,
                    },
                },
            ],
            term: RTerm::Return(Some(ValueId(6))),
        }]),
    };

    // 3. Rule 2: Loop-carried accumulator `acc` updated by `acc + init` with `<` unsigned exit test
    //    promotes `acc` and `next_acc` to `Word32` while paying `>>> 0` only at the `<` test.
    let f_loop = Func {
        item: mk_item(503),
        sig: Signature {
            arguments: vec![t_u32, t_u32],
            result: t_u32,
            abi: AbiSignature::default(),
        },
        values: IndexVec::from(vec![
            vdef(t_u32),  // v0: init
            vdef(t_u32),  // v1: limit
            vdef(t_u32),  // v2: loop param acc
            vdef(t_u32),  // v3: next_acc = acc + init
            vdef(t_bool), // v4: acc < limit
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![
            RBlock {
                params: vec![ValueId(0), ValueId(1)],
                plain_ops: vec![],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId(1),
                    args: vec![ValueId(0)],
                }),
            },
            RBlock {
                params: vec![ValueId(2)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Binary {
                            op: BinaryOp::Add,
                            l: ValueId(2),
                            r: ValueId(0),
                            ty: t_u32,
                        },
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::Binary {
                            op: BinaryOp::Lt,
                            l: ValueId(2),
                            r: ValueId(1),
                            ty: t_u32,
                        },
                    },
                ],
                term: RTerm::Switch {
                    scrut: ValueId(4),
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget {
                            block: RBlockId(1),
                            args: vec![ValueId(3)],
                        },
                    }],
                    default: BlockTarget {
                        block: RBlockId(2),
                        args: vec![],
                    },
                },
            },
            RBlock {
                params: vec![],
                plain_ops: vec![],
                term: RTerm::Return(Some(ValueId(1))),
            },
        ]),
    };

    let interns = Interns::new();
    let run = |f: &Func| {
        let n = f.values.len();
        let mut defs = IndexVec::from_elem(None, n);
        for (bi, b) in f.blocks.iter_enumerated() {
            for (oi, op) in b.all_ops().enumerate() {
                if let Some(r) = op.result {
                    defs[r] = Some((bi.0, oi as u32));
                }
            }
        }
        let empty_pairs = BTreeMap::new();
        let empty_smi = BTreeSet::new();
        let empty_range = BTreeSet::new();
        let empty_i64 = IndexVec::from_elem(false, n);
        let empty_i128 = IndexVec::from_elem(false, n);
        let empty_fused = BTreeMap::new();
        super::compute_u32_reprs(&super::U32ReprInputs {
            func: f,
            table: &table,
            interns: &interns,
            defs: &defs,
            carried_pairs: &empty_pairs,
            smi_u32_fields: &empty_smi,
            range_smi_i31: &empty_range,
            i64_pair_values: &empty_i64,
            i128_limb_values: &empty_i128,
            fused_be_bytes: &empty_fused,
            native_vec_enabled: false,
            smi_arr_vec_types: None,
            optimized: true,
        })
    };

    let a1 = run(&f_underflow);
    assert_eq!(
        a1.reprs[ValueId(2)],
        U32Repr::Uint32,
        "Rule 3: single-sink unsigned underflow guard `a - b < 259` must remain Uint32"
    );
    assert_eq!(a1.reprs[ValueId(3)], U32Repr::SmiI31);

    let a2 = run(&f_local_arr);
    assert!(
        a2.local_ta.i32_array_vals[ValueId(2)],
        "non-escaping local [0u32; 16] with read should promote to Int32Array"
    );
    assert!(a2.local_ta.i32_elem_ptrs[ValueId(4)]);
    assert_eq!(
        a2.reprs[ValueId(5)],
        U32Repr::Word32,
        "element load feeding BitXor should stay Word32 with zero >>> 0"
    );
    assert_eq!(
        a2.reprs[ValueId(6)],
        U32Repr::Uint32,
        "returned u32 must stay canonical Uint32"
    );

    let a3 = run(&f_loop);
    assert_eq!(
        a3.reprs[ValueId(2)],
        U32Repr::Word32,
        "Rule 2: loop-carried u32 accumulator with 1 unsigned sink should promote to Word32"
    );
    assert_eq!(
        a3.reprs[ValueId(3)],
        U32Repr::Word32,
        "Rule 2: arithmetic backedge feeding Word32 loop param should stay Word32"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "positive and negative tests for ta_write_bits provenance, expr_for_modular_ta_store, and NativeVecPush"
)]
fn modular_ta_write_bits_provenance_and_store_mask_stripping_positive_and_negative() {
    use super::super::call::Lowered;
    use super::super::Opts;
    use crate::analysis::heap::HeapPlan;
    use crate::item::{ItemSummary, JsName};
    use crate::lower::plan::Plan;
    use mires_jir_ssa::repr::{
        BlockTarget, Carrier, Func, Op, Proj, RBlock, RBlockId, RCallee, RTerm, Root, SwitchCase,
        ValueDef,
    };
    use mires_object::item::StandardOperation;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{AbiSignature, CallSemantic, ConstTree, ItemId, Signature};
    use mires_object::jir::types::{FloatWidth, PointerForm};
    use mires_object::jir::StrId;
    use std::collections::{BTreeMap, BTreeSet};

    let interns = Interns::new();
    let mut table = TypeTable::new();
    let t_u8 = TypeId(1);
    let t_u16 = TypeId(2);
    let t_i16 = TypeId(3);
    let t_u32 = TypeId(4);
    let t_u64 = TypeId(5);
    let t_f32 = TypeId(6);
    let t_f64 = TypeId(7);
    let t_bool = TypeId(8);
    let t_sl_u8 = TypeId(10);
    let t_sl_u16 = TypeId(11);
    let t_sl_i16 = TypeId(12);
    let t_sl_u32 = TypeId(13);
    let t_sl_f32 = TypeId(14);
    let t_ref_sl_u8 = TypeId(20);
    let t_ref_sl_u16 = TypeId(21);
    let t_ref_sl_i16 = TypeId(22);
    let t_ref_sl_u32 = TypeId(23);
    let t_ref_sl_f32 = TypeId(24);
    let t_mut_u8 = TypeId(30);
    let t_mut_u16 = TypeId(31);
    let t_mut_i16 = TypeId(32);
    let t_mut_u32 = TypeId(33);
    let t_mut_f32 = TypeId(34);
    let t_arr16_u16 = TypeId(40);
    let t_vec_u16 = TypeId(41);
    let t_mut_vec_u16 = TypeId(42);
    let t_unit = TypeId(43);

    table.insert(scalar_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        Some((false, 8)),
    ));
    table.insert(scalar_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        },
        2,
        Some((false, 16)),
    ));
    table.insert(scalar_desc(
        3,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W16,
        },
        2,
        Some((true, 16)),
    ));
    table.insert(scalar_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        Some((false, 32)),
    ));
    table.insert(scalar_desc(
        5,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        8,
        Some((false, 64)),
    ));
    table.insert(scalar_desc(6, TypeKind::Float(FloatWidth::F32), 4, None));
    table.insert(scalar_desc(7, TypeKind::Float(FloatWidth::F64), 8, None));
    table.insert(scalar_desc(8, TypeKind::Bool, 1, None));
    table.insert(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            peeled: t_unit,
            transparent: None,
            crosses_transparent_union: false,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    for (sl, ref_sl, mut_e, elem) in [
        (t_sl_u8, t_ref_sl_u8, t_mut_u8, t_u8),
        (t_sl_u16, t_ref_sl_u16, t_mut_u16, t_u16),
        (t_sl_i16, t_ref_sl_i16, t_mut_i16, t_i16),
        (t_sl_u32, t_ref_sl_u32, t_mut_u32, t_u32),
        (t_sl_f32, t_ref_sl_f32, t_mut_f32, t_f32),
    ] {
        table.insert(TypeDescriptor {
            id: sl,
            name: None,
            kind: TypeKind::Slice(elem),
            layout: LayoutFacts::default(),
            js: JsFacts {
                is_indirect: true,
                needs_clone: false,
                peeled: sl,
                transparent: None,
                crosses_transparent_union: false,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Plain,
                is_freeze: false,
            },
        });
        table.insert(TypeDescriptor {
            id: ref_sl,
            name: None,
            kind: TypeKind::Reference {
                pointee: sl,
                mutable: true,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                peeled: ref_sl,
                transparent: None,
                crosses_transparent_union: false,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice),
                is_freeze: false,
            },
        });
        table.insert(TypeDescriptor {
            id: mut_e,
            name: None,
            kind: TypeKind::Reference {
                pointee: elem,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: false,
                needs_clone: false,
                peeled: mut_e,
                transparent: None,
                crosses_transparent_union: false,
                byte_element: false,
                shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Slot),
                is_freeze: false,
            },
        });
    }
    table.insert(TypeDescriptor {
        id: t_arr16_u16,
        name: None,
        kind: TypeKind::Array {
            element: t_u16,
            length: 16,
        },
        layout: LayoutFacts::sized(32, std::num::NonZeroU64::new(2).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            peeled: t_arr16_u16,
            transparent: None,
            crosses_transparent_union: false,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    table.insert(TypeDescriptor {
        id: t_vec_u16,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 41,
            },
            args: vec![t_u16],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: StrId(0),
                fields: mires_object::index_vec::IndexVec::new(),
                meta: mires_object::jir::types::StructMeta {
                    candidate: mires_object::jir::types::StructCandidate::Vec(
                        mires_object::jir::types::HeapAllocator::Global,
                    ),
                    ..mires_object::jir::types::StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            needs_clone: false,
            peeled: t_vec_u16,
            transparent: None,
            crosses_transparent_union: false,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    });
    table.insert(TypeDescriptor {
        id: t_mut_vec_u16,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_vec_u16,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            peeled: t_mut_vec_u16,
            transparent: None,
            crosses_transparent_union: false,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Pointer(PointerForm::Thin),
            is_freeze: false,
        },
    });

    let vdef = |ty| ValueDef {
        ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    };
    let mk_item = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: h,
        },
        instantiation: 1,
    };
    let mk_nv_slice = |res: ValueId, recv: ValueId| Op {
        result: Some(res),
        origin: OriginId(0),
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: mk_item(900),
                link_name: StrId(0),
            },
            args: vec![recv],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
        },
    };

    // Part 1: Provenance (`ta_write_bits`) positive & negative checks.
    // Params: v0=dummy_recv, v1=idx, v2=unverified &mut [u16], v3=cond:bool
    let f_prov = Func {
        item: mk_item(601),
        sig: Signature {
            arguments: vec![t_u32, t_u32, t_ref_sl_u16, t_bool],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        values: IndexVec::from(vec![
            vdef(t_u32),        // v0: recv placeholder
            vdef(t_u32),        // v1: idx
            vdef(t_ref_sl_u16), // v2: unverified &mut [u16] param (MUST stay 0)
            vdef(t_bool),       // v3: branch cond
            vdef(t_ref_sl_u8),  // v4: NativeVecAsMutSlice -> &mut [u8]
            vdef(t_ref_sl_u16), // v5: NativeVecAsMutSlice -> &mut [u16]
            vdef(t_ref_sl_i16), // v6: NativeVecAsMutSlice -> &mut [i16]
            vdef(t_ref_sl_u32), // v7: NativeVecAsMutSlice -> &mut [u32]
            vdef(t_ref_sl_f32), // v8: NativeVecAsMutSlice -> &mut [f32] (MUST stay 0)
            vdef(t_mut_u8),     // v9: &mut u8 (8)
            vdef(t_mut_u16),    // v10: &mut u16 (16)
            vdef(t_mut_i16),    // v11: &mut i16 (16)
            vdef(t_mut_u32),    // v12: &mut u32 (32)
            vdef(t_mut_f32),    // v13: &mut f32 (0)
            vdef(t_mut_u16),    // v14: &mut u16 from unverified param v2 (0)
            vdef(t_u16),        // v15: 0u16
            vdef(t_arr16_u16),  // v16: [0u16; 16]
            vdef(t_mut_u16),    // v17: &mut u16 into local [u16; 16] (16)
            vdef(t_mut_u16),    // v18: merge BlockParam(v10, v17) -> uniform 16
            vdef(t_mut_u16),    // v19: merge BlockParam(v10, v14) -> mixed (0)
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![
            RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3)],
                plain_ops: vec![
                    mk_nv_slice(ValueId(4), ValueId(0)),
                    mk_nv_slice(ValueId(5), ValueId(0)),
                    mk_nv_slice(ValueId(6), ValueId(0)),
                    mk_nv_slice(ValueId(7), ValueId(0)),
                    mk_nv_slice(ValueId(8), ValueId(0)),
                    Op {
                        result: Some(ValueId(9)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Value(ValueId(4)),
                            path: vec![Proj::Deref, Proj::Index(ValueId(1))],
                            mutable: true,
                        },
                    },
                    Op {
                        result: Some(ValueId(10)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Value(ValueId(5)),
                            path: vec![Proj::Deref, Proj::Index(ValueId(1))],
                            mutable: true,
                        },
                    },
                    Op {
                        result: Some(ValueId(11)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Value(ValueId(6)),
                            path: vec![Proj::Deref, Proj::Index(ValueId(1))],
                            mutable: true,
                        },
                    },
                    Op {
                        result: Some(ValueId(12)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Value(ValueId(7)),
                            path: vec![Proj::Deref, Proj::Index(ValueId(1))],
                            mutable: true,
                        },
                    },
                    Op {
                        result: Some(ValueId(13)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Value(ValueId(8)),
                            path: vec![Proj::Deref, Proj::Index(ValueId(1))],
                            mutable: true,
                        },
                    },
                    Op {
                        result: Some(ValueId(14)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Value(ValueId(2)),
                            path: vec![Proj::Deref, Proj::Index(ValueId(1))],
                            mutable: true,
                        },
                    },
                    Op {
                        result: Some(ValueId(15)),
                        origin: OriginId(0),
                        kind: OpKind::Const(ConstTree::Scalar {
                            bits: 0,
                            width: mires_object::jir::types::IntWidth::W16,
                        }),
                    },
                    Op {
                        result: Some(ValueId(16)),
                        origin: OriginId(0),
                        kind: OpKind::Repeat {
                            v: ValueId(15),
                            count: 16,
                        },
                    },
                    Op {
                        result: Some(ValueId(17)),
                        origin: OriginId(0),
                        kind: OpKind::BorrowView {
                            root: Root::Value(ValueId(16)),
                            path: vec![Proj::Index(ValueId(1))],
                            mutable: true,
                        },
                    },
                ],
                term: RTerm::Switch {
                    scrut: ValueId(3),
                    scrut_ty: t_bool,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget {
                            block: RBlockId(1),
                            args: vec![ValueId(10), ValueId(10)],
                        },
                    }],
                    default: BlockTarget {
                        block: RBlockId(1),
                        args: vec![ValueId(17), ValueId(14)],
                    },
                },
            },
            RBlock {
                params: vec![ValueId(18), ValueId(19)],
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            },
        ]),
    };

    let n = f_prov.values.len();
    let mut defs = IndexVec::from_elem(None, n);
    for (bi, b) in f_prov.blocks.iter_enumerated() {
        for (oi, op) in b.all_ops().enumerate() {
            if let Some(r) = op.result {
                defs[r] = Some((bi.0, oi as u32));
            }
        }
    }
    let analysis = super::compute_u32_reprs(&super::U32ReprInputs {
        func: &f_prov,
        table: &table,
        interns: &interns,
        defs: &defs,
        carried_pairs: &BTreeMap::new(),
        smi_u32_fields: &BTreeSet::new(),
        range_smi_i31: &BTreeSet::new(),
        i64_pair_values: &IndexVec::from_elem(false, n),
        i128_limb_values: &IndexVec::from_elem(false, n),
        fused_be_bytes: &BTreeMap::new(),
        native_vec_enabled: true,
        smi_arr_vec_types: None,
        optimized: true,
    });
    let bits = &analysis.local_ta.ta_write_bits;
    assert_eq!(bits[ValueId(9)], 8, "NativeVec<u8> slice element -> 8");
    assert_eq!(bits[ValueId(10)], 16, "NativeVec<u16> slice element -> 16");
    assert_eq!(bits[ValueId(11)], 16, "NativeVec<i16> slice element -> 16");
    assert_eq!(bits[ValueId(12)], 32, "NativeVec<u32> slice element -> 32");
    assert_eq!(bits[ValueId(13)], 0, "NativeVec<f32> MUST fail closed -> 0");
    assert_eq!(
        bits[ValueId(14)],
        0,
        "unverified &mut [u16] entry param MUST fail closed -> 0"
    );
    assert_eq!(bits[ValueId(17)], 16, "local [u16; 16] element -> 16");
    assert_eq!(bits[ValueId(18)], 16, "uniform-width BlockParam -> 16");
    assert_eq!(
        bits[ValueId(19)],
        0,
        "mixed verified + unverified BlockParam MUST fail closed -> 0"
    );

    // Part 2: `expr_for_modular_ta_store` & `NativeVecPush` vs `NativeVecPushMut` lowering.
    // Params: v0=x:u32, v1=y:u16, v2=big:u64, v3=fl:f64, v4=vec:&mut Vec<u16>
    let f_store = Func {
        item: mk_item(602),
        sig: Signature {
            arguments: vec![t_u32, t_u16, t_u64, t_f64, t_mut_vec_u16],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        values: IndexVec::from(vec![
            vdef(t_u32),         // v0: x
            vdef(t_u16),         // v1: y
            vdef(t_u64),         // v2: big (BigInt)
            vdef(t_f64),         // v3: fl (Float)
            vdef(t_mut_vec_u16), // v4: &mut Vec<u16>
            vdef(t_u8),          // v5: x as u8
            vdef(t_u16),         // v6: x as u16
            vdef(t_i16),         // v7: x as i16
            vdef(t_u16),         // v8: (x as u16) + y (inline modular Binary)
            vdef(t_u16),         // v9: big as u16 (BigInt -> MUST keep conversion)
            vdef(t_u16),         // v10: fl as u16 (FloatToInt -> MUST keep clamp)
            vdef(t_u8),          // v11: x as u8 (inner narrow)
            vdef(t_u16),         // v12: (x as u8) as u16 (MUST keep inner & 255)
            vdef(t_u16),         // v13: x as u16 for NativeVecPush
            vdef(t_u16),         // v14: x as u16 for NativeVecPushMut
            vdef(t_mut_u16),     // v15: push_mut result
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3), ValueId(4)],
            plain_ops: vec![
                Op {
                    result: Some(ValueId(5)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: ValueId(0),
                        from: t_u32,
                        to: t_u8,
                    },
                },
                Op {
                    result: Some(ValueId(6)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: ValueId(0),
                        from: t_u32,
                        to: t_u16,
                    },
                },
                Op {
                    result: Some(ValueId(7)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: ValueId(0),
                        from: t_u32,
                        to: t_i16,
                    },
                },
                Op {
                    result: Some(ValueId(8)),
                    origin: OriginId(0),
                    kind: OpKind::Binary {
                        op: BinaryOp::Add,
                        l: ValueId(6),
                        r: ValueId(1),
                        ty: t_u16,
                    },
                },
                Op {
                    result: Some(ValueId(9)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: ValueId(2),
                        from: t_u64,
                        to: t_u16,
                    },
                },
                Op {
                    result: Some(ValueId(10)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::FloatToInt,
                        v: ValueId(3),
                        from: t_f64,
                        to: t_u16,
                    },
                },
                Op {
                    result: Some(ValueId(11)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: ValueId(0),
                        from: t_u32,
                        to: t_u8,
                    },
                },
                Op {
                    result: Some(ValueId(12)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: ValueId(11),
                        from: t_u8,
                        to: t_u16,
                    },
                },
                Op {
                    result: Some(ValueId(13)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: ValueId(0),
                        from: t_u32,
                        to: t_u16,
                    },
                },
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(901),
                            link_name: StrId(0),
                        },
                        args: vec![ValueId(4), ValueId(13)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                    },
                },
                Op {
                    result: Some(ValueId(14)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::IntToInt,
                        v: ValueId(0),
                        from: t_u32,
                        to: t_u16,
                    },
                },
                Op {
                    result: Some(ValueId(15)),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: mk_item(902),
                            link_name: StrId(0),
                        },
                        args: vec![ValueId(4), ValueId(14)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecPushMut),
                    },
                },
            ],
            term: RTerm::Return(None),
        }]),
    };

    let mut plan = Plan::default();
    for i in 0..5u32 {
        plan.names.insert(ValueId(i), format!("p{i}"));
    }
    for i in 5..=14u32 {
        plan.inline.insert(ValueId(i));
    }
    plan.names.insert(ValueId(15), "res15".to_string());

    let summary = ItemSummary::synthetic_available(JsName::from("f_store"), None);
    let opts = Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let heap = HeapPlan::default().with_native_vec(true);
    let _plans_3 = crate::lower::WholeProgramPlans {
        heap: &heap,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &f_store,
        &plan,
        &table,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_3,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );

    let e_u8 = jsast::expr_to_string(&cx.expr_for_modular_ta_store(ValueId(5), 8).unwrap());
    assert_eq!(cx.modular_ta_write_bits(ValueId(0)), None);
    assert_eq!(e_u8, "p0", "u32 as u8 into Uint8Array must strip `& 255`");

    let e_u16 = jsast::expr_to_string(&cx.expr_for_modular_ta_store(ValueId(6), 16).unwrap());
    assert_eq!(
        e_u16, "p0",
        "u32 as u16 into Uint16Array must strip `& 65535`"
    );

    let e_i16 = jsast::expr_to_string(&cx.expr_for_modular_ta_store(ValueId(7), 16).unwrap());
    assert_eq!(
        e_i16, "p0",
        "u32 as i16 into Int16Array must strip `<< 16 >> 16`"
    );

    let e_add = jsast::expr_to_string(&cx.expr_for_modular_ta_store(ValueId(8), 16).unwrap());
    assert_eq!(
        e_add, "p0 + p1",
        "inline u16 Add into Uint16Array must strip outer `& 65535` and inner cast mask"
    );

    // Negative: BigInt `u64 as u16` MUST NOT strip conversion.
    let e_big = jsast::expr_to_string(&cx.expr_for_modular_ta_store(ValueId(9), 16).unwrap());
    assert!(
        e_big.contains("Number") || e_big.contains("asUintN") || e_big.contains("65535"),
        "BigInt u64 -> u16 MUST keep Number/BigInt conversion, got: {e_big}"
    );
    assert_ne!(e_big, "p2");

    // Negative: `FloatToInt` `f64 as u16` MUST NOT strip clamping.
    let e_fl = jsast::expr_to_string(&cx.expr_for_modular_ta_store(ValueId(10), 16).unwrap());
    assert_ne!(
        e_fl, "p3",
        "FloatToInt f64 -> u16 MUST keep saturating clamp, got: {e_fl}"
    );

    // Negative: widening `(x as u8) as u16` MUST keep inner `& 255` on `u8`.
    let e_wide = jsast::expr_to_string(&cx.expr_for_modular_ta_store(ValueId(12), 16).unwrap());
    assert!(
        e_wide.contains("255"),
        "widening (x as u8) as u16 MUST preserve inner u8 `& 255`, got: {e_wide}"
    );
    assert!(
        !e_wide.contains("65535"),
        "widening (x as u8) as u16 should omit outer `& 65535`, got: {e_wide}"
    );

    // Positive: `NativeVecPush` (`!is_mut`) on `Vec<u16>` strips `& 65535`.
    let push_op = &f_store.blocks[RBlockId(0)].plain_ops[9];
    let push_lowered = cx
        .lower_native_vec_call(
            push_op,
            StandardOperation::NativeVecPush,
            &[ValueId(4), ValueId(13)],
        )
        .unwrap()
        .expect("NativeVecPush lowered");
    let push_js = match push_lowered {
        Lowered::Done(stmts) => stmts
            .iter()
            .map(jsast::stmt_to_string)
            .collect::<Vec<_>>()
            .join("\n"),
        _ => panic!("expected Done for NativeVecPush"),
    };
    assert!(
        !push_js.contains("65535"),
        "NativeVecPush on Vec<u16> must strip `& 65535`: {push_js}"
    );

    // Negative: `NativeVecPushMut` (`is_mut`) MUST keep `& 65535` (fail closed!).
    let push_mut_op = &f_store.blocks[RBlockId(0)].plain_ops[11];
    let push_mut_lowered = cx
        .lower_native_vec_call(
            push_mut_op,
            StandardOperation::NativeVecPushMut,
            &[ValueId(4), ValueId(14)],
        )
        .unwrap()
        .expect("NativeVecPushMut lowered");
    let push_mut_js = match push_mut_lowered {
        Lowered::Value(stmts, expr) => {
            let mut s = stmts
                .iter()
                .map(jsast::stmt_to_string)
                .collect::<Vec<_>>()
                .join("\n");
            s.push_str(&jsast::expr_to_string(&expr));
            s
        }
        _ => panic!("expected Value for NativeVecPushMut"),
    };
    assert!(
        push_mut_js.contains("65535"),
        "NativeVecPushMut MUST fail closed and keep `& 65535`: {push_mut_js}"
    );
}
