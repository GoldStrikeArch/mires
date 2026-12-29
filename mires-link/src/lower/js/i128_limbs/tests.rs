use std::collections::BTreeMap;

use mires_jir_ssa::repr::{BlockTarget, Func, FuncBuilder, OpKind, RTerm, SwitchCase, ValueId};
use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};
use mires_object::index_vec::IndexVec;
use mires_object::item::JsName;
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, BinaryOp, Body, BodySemantic, CastKind, ConstTree, DefinitionId, FnBody,
    InlineHint, ItemId, Signature, UnaryOp,
};
use mires_object::jir::summary::ItemSummary;
use mires_object::jir::types::{
    FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor, TypeId,
    TypeKind,
};
use mires_object::opts::{OptimizerConfig, Opts, Profile};

use super::super::i64_pair::Int32Expr;
use super::super::value::OrderingExprs;
use super::super::{function, JsCx};
use super::*;
use crate::lower::{fuse, structure, LowerInput};

const NO_ORIGIN: OriginId = OriginId(0);
const UNIT: TypeId = TypeId(1);
const BOOL: TypeId = TypeId(2);
const U8: TypeId = TypeId(3);
const U32: TypeId = TypeId(4);
const I32: TypeId = TypeId(5);
const U64: TypeId = TypeId(6);
const I64: TypeId = TypeId(7);
const U128: TypeId = TypeId(8);
const I128: TypeId = TypeId(9);
const ARR_U8_16: TypeId = TypeId(10);
const TUP_U64_U64: TypeId = TypeId(11);
const TUP_U64_I64: TypeId = TypeId(12);
const TUP_U128_BOOL: TypeId = TypeId(13);

fn item(id: u64) -> ItemId {
    ItemId {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: id,
        },
        instantiation: 0,
    }
}

fn sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
    Signature {
        abi: AbiSignature {
            parameters: arguments.len() as u16,
            spread: None,
            caller_location: false,
            inline: InlineHint::None,
        },
        arguments,
        result,
    }
}

fn base_desc(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap()),
        js: JsFacts {
            is_indirect: size == 0,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            byte_element: false,
            shape: mires_object::jir::types::JsShape::Plain,
            is_freeze: false,
        },
    }
}

fn int_desc(id: TypeId, signed: bool, bits: u32) -> TypeDescriptor {
    let width = IntWidth::from_bits(bits).unwrap();
    let mut d = base_desc(
        id,
        TypeKind::Integer { signed, width },
        u64::from(width.bytes()),
    );
    d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts { signed, width });
    d
}

fn tuple_desc(id: TypeId, elems: Vec<TypeId>, size: u64) -> TypeDescriptor {
    let mut d = base_desc(id, TypeKind::Tuple(elems.clone()), size);
    d.js.is_indirect = true;
    d.js.needs_clone = true;
    d.js.shape = mires_object::jir::types::JsShape::PositionalFields(
        mires_object::index_vec::IndexVec::from(
            elems
                .into_iter()
                .enumerate()
                .map(|(i, ty)| FieldDescriptor {
                    key: FieldKey::Index(i as u32),
                    ty,
                    offset: (i as u64) * 8,
                })
                .collect::<Vec<_>>(),
        ),
    );
    d
}

fn test_interns() -> Interns {
    let mut interns = Interns::new();
    interns.intern_type(base_desc(UNIT, TypeKind::Tuple(Vec::new()), 0));
    interns.intern_type(base_desc(BOOL, TypeKind::Bool, 1));
    interns.intern_type(int_desc(U8, false, 8));
    interns.intern_type(int_desc(U32, false, 32));
    interns.intern_type(int_desc(I32, true, 32));
    interns.intern_type(int_desc(U64, false, 64));
    interns.intern_type(int_desc(I64, true, 64));
    interns.intern_type(int_desc(U128, false, 128));
    interns.intern_type(int_desc(I128, true, 128));
    let mut a16 = base_desc(
        ARR_U8_16,
        TypeKind::Array {
            element: U8,
            length: 16,
        },
        16,
    );
    a16.js.is_indirect = true;
    a16.js.needs_clone = true;
    a16.js.byte_element = true;
    interns.intern_type(a16);
    interns.intern_type(tuple_desc(TUP_U64_U64, vec![U64, U64], 16));
    interns.intern_type(tuple_desc(TUP_U64_I64, vec![U64, I64], 16));
    interns.intern_type(tuple_desc(TUP_U128_BOOL, vec![U128, BOOL], 32));
    interns
}

fn with_speed_cx(f: impl FnOnce(&mut JsCx<'_>, &mut Vec<Stmt>)) {
    let mut b = FuncBuilder::new(item(1), sig(Vec::new(), UNIT));
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let func = b.finish();
    let interns = test_interns();
    let opts = Opts::default()
        .with_optimizer(OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(JsName::from("test"), None);
    let mut cx = JsCx::new(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        None,
    );
    let mut stmts = Vec::new();
    f(&mut cx, &mut stmts);
}

fn emit_fn(
    name: &str,
    params: &[&str],
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    ret: Expr,
) -> String {
    let temps = cx.temps();
    let mut body = Vec::new();
    if !temps.is_empty() {
        body.push(jsast::lets(temps.into_iter().map(|t| (t, None)).collect()));
    }
    body.extend(std::mem::take(stmts));
    body.push(Stmt::Return(Some(ret)));
    jsast::stmt_to_string(&jsast::function(
        name,
        params.iter().map(|s| (*s).to_owned()).collect(),
        body,
    ))
}

fn lower_fn(name: &str, func: &Func, interns: &Interns, profile: Profile) -> String {
    let opts = Opts::default()
        .with_optimizer(OptimizerConfig::on())
        .with_profile(Some(profile));
    let plan = fuse::plan_raw(func, None, &interns.types, interns, &opts);
    let structured = structure::structure_raw(func, &plan, &interns.types).expect("structure");
    let summary = ItemSummary::synthetic_available(JsName::from(name), None);
    let body = Body::Function(FnBody {
        item: func.item,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: func.sig.clone(),
    });
    let js_name = JsName::new(name.to_owned());
    let _plans_1 = crate::lower::WholeProgramPlans {
        items: crate::lower::js::host::EMPTY_ITEMS,
        drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
        vtables: &crate::lower::js::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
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
        str_repr: crate::lower::StrWireRepr::Bytes,
        origin_object: None,
        plans: &_plans_1,
        ascii: None,
    };
    let lowered = function::lower_raw(
        &input,
        func,
        &plan,
        structured.region,
        crate::lower::LoweringPhase::SizeProbe,
    )
    .unwrap_or_else(|d| panic!("lowering `{name}` declined: {d}"));
    jsast::stmt_to_string(&lowered.decl)
}

fn run_node(label: &str, script: &str) {
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(script)
        .output()
        .expect("node must run");
    assert!(
        out.status.success(),
        "{label} Node verification failed:\nstdout: {}\nstderr: {}\nscript:\n{script}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

const NODE_LIMB_HELPERS: &str = r#"
const toLimbs = x => [
  Number(BigInt.asIntN(32, x)),
  Number(BigInt.asIntN(32, x >> 32n)),
  Number(BigInt.asIntN(32, x >> 64n)),
  Number(BigInt.asIntN(32, x >> 96n)),
];
const fromLimbsU = ([l0, l1, l2, l3]) =>
  (BigInt(l3 >>> 0) << 96n) | (BigInt(l2 >>> 0) << 64n) | (BigInt(l1 >>> 0) << 32n) | BigInt(l0 >>> 0);
const fromLimbsS = ([l0, l1, l2, l3]) =>
  (BigInt(l3) << 96n) | (BigInt(l2 >>> 0) << 64n) | (BigInt(l1 >>> 0) << 32n) | BigInt(l0 >>> 0);
const checkInt32Limbs = (arr, label) => {
  for (let i = 0; i < 4; i++) {
    const v = arr[i];
    if (typeof v !== "number" || (v | 0) !== v || Object.is(v, -0)) {
      throw new Error(`${label}[${i}] not normalized Int32: ${v}`);
    }
  }
};
"#;

#[test]
fn add_sub_neg_overflow_and_bk_neg1_carry_edge_cases_in_node() {
    let mut fns = Vec::new();
    let a = || I128LimbsExpr::from_names(["a0", "a1", "a2", "a3"]);
    let b = || I128LimbsExpr::from_names(["b0", "b1", "b2", "b3"]);
    let ab = ["a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3"];

    with_speed_cx(|cx, stmts| {
        let r = add_limbs(cx, stmts, a(), b());
        fns.push(emit_fn(
            "add128",
            &ab,
            cx,
            stmts,
            jsast::array(r.into_array().to_vec()),
        ));
    });
    with_speed_cx(|cx, stmts| {
        let r = sub_limbs(cx, stmts, a(), b());
        fns.push(emit_fn(
            "sub128",
            &ab,
            cx,
            stmts,
            jsast::array(r.into_array().to_vec()),
        ));
    });
    with_speed_cx(|cx, stmts| {
        let r = neg_limbs(cx, stmts, a());
        fns.push(emit_fn(
            "neg128",
            &["a0", "a1", "a2", "a3"],
            cx,
            stmts,
            jsast::array(r.into_array().to_vec()),
        ));
    });
    for (fname, op, signed) in [
        ("uadd_ovf", BinaryOp::AddWithOverflow, false),
        ("sadd_ovf", BinaryOp::AddWithOverflow, true),
        ("usub_ovf", BinaryOp::SubWithOverflow, false),
        ("ssub_ovf", BinaryOp::SubWithOverflow, true),
    ] {
        with_speed_cx(|cx, stmts| {
            let (r, ovf) = with_overflow_limbs(cx, stmts, op, signed, a(), b());
            fns.push(emit_fn(
                fname,
                &ab,
                cx,
                stmts,
                jsast::array(vec![jsast::array(r.into_array().to_vec()), ovf]),
            ));
        });
    }
    for (fname, add, signed) in [
        ("usat_add", true, false),
        ("ssat_add", true, true),
        ("usat_sub", false, false),
        ("ssat_sub", false, true),
    ] {
        with_speed_cx(|cx, stmts| {
            let r = saturating_limbs(cx, stmts, add, signed, a(), b());
            fns.push(emit_fn(
                fname,
                &ab,
                cx,
                stmts,
                jsast::array(r.into_array().to_vec()),
            ));
        });
    }

    let js = fns.join("\n");
    let script = format!(
        r#"{NODE_LIMB_HELPERS}
{js}
const U128_MAX = (1n << 128n) - 1n;
const I128_MAX = (1n << 127n) - 1n;
const I128_MIN = -(1n << 127n);
// Stress b_k = -1 (0xffffffff) carry/borrow chains across every limb boundary!
const vals = [
  0n, 1n, 2n, 0xffffffffn, 0x100000000n, 0xffffffff_ffffffffn, 0x1_00000000_00000000n,
  0xffffffff_ffffffff_ffffffffn, 0x1_00000000_00000000_00000000n,
  0x7fffffff_ffffffff_ffffffff_ffffffffn, 0x80000000_00000000_00000000_00000000n,
  0xffffffff_00000000_ffffffff_ffffffffn, 0x00000000_ffffffff_00000000_ffffffffn,
  U128_MAX - 1n, U128_MAX,
];
for (const av of vals) {{
  const al = toLimbs(av);
  const nr = neg128(...al);
  checkInt32Limbs(nr, "neg128");
  if (fromLimbsU(nr) !== BigInt.asUintN(128, -av)) throw new Error(`neg mismatch ${{av}}`);
  for (const bv of vals) {{
    const bl = toLimbs(bv);
    const ar = add128(...al, ...bl);
    checkInt32Limbs(ar, "add128");
    if (fromLimbsU(ar) !== BigInt.asUintN(128, av + bv)) throw new Error(`add mismatch ${{av}} + ${{bv}}`);

    const sr = sub128(...al, ...bl);
    checkInt32Limbs(sr, "sub128");
    if (fromLimbsU(sr) !== BigInt.asUintN(128, av - bv)) throw new Error(`sub mismatch ${{av}} - ${{bv}}`);

    const [uar, uao] = uadd_ovf(...al, ...bl);
    checkInt32Limbs(uar, "uadd_ovf");
    if (fromLimbsU(uar) !== BigInt.asUintN(128, av + bv) || uao !== (av + bv > U128_MAX))
      throw new Error(`uadd_ovf mismatch ${{av}} + ${{bv}}`);

    const [usr, uso] = usub_ovf(...al, ...bl);
    checkInt32Limbs(usr, "usub_ovf");
    if (fromLimbsU(usr) !== BigInt.asUintN(128, av - bv) || uso !== (av < bv))
      throw new Error(`usub_ovf mismatch ${{av}} - ${{bv}}`);

    const sa = BigInt.asIntN(128, av), sb = BigInt.asIntN(128, bv);
    const [sar, sao] = sadd_ovf(...al, ...bl);
    checkInt32Limbs(sar, "sadd_ovf");
    const ssum = sa + sb;
    if (fromLimbsS(sar) !== BigInt.asIntN(128, ssum) || sao !== (ssum > I128_MAX || ssum < I128_MIN))
      throw new Error(`sadd_ovf mismatch ${{sa}} + ${{sb}}`);

    const [ssr, sso] = ssub_ovf(...al, ...bl);
    checkInt32Limbs(ssr, "ssub_ovf");
    const sdiff = sa - sb;
    if (fromLimbsS(ssr) !== BigInt.asIntN(128, sdiff) || sso !== (sdiff > I128_MAX || sdiff < I128_MIN))
      throw new Error(`ssub_ovf mismatch ${{sa}} - ${{sb}}`);

    const usa = usat_add(...al, ...bl);
    if (fromLimbsU(usa) !== (av + bv > U128_MAX ? U128_MAX : av + bv)) throw new Error("usat_add");
    const uss = usat_sub(...al, ...bl);
    if (fromLimbsU(uss) !== (av < bv ? 0n : av - bv)) throw new Error("usat_sub");
    const ssa = ssat_add(...al, ...bl);
    const expSsa = ssum > I128_MAX ? I128_MAX : ssum < I128_MIN ? I128_MIN : ssum;
    if (fromLimbsS(ssa) !== expSsa) throw new Error("ssat_add");
    const sss = ssat_sub(...al, ...bl);
    const expSss = sdiff > I128_MAX ? I128_MAX : sdiff < I128_MIN ? I128_MIN : sdiff;
    if (fromLimbsS(sss) !== expSss) throw new Error("ssat_sub");
  }}
}}"#
    );
    run_node("add_sub_neg_overflow_and_bk_neg1_carry_edge_cases", &script);
}

#[test]
fn cmp_and_three_way_ordering_signed_and_unsigned_in_node() {
    let a = || I128LimbsExpr::from_names(["a0", "a1", "a2", "a3"]);
    let b = || I128LimbsExpr::from_names(["b0", "b1", "b2", "b3"]);
    let ab = ["a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3"];
    let mut fns = Vec::new();
    for (fname, op, signed) in [
        ("eq128", BinaryOp::Eq, false),
        ("ne128", BinaryOp::Ne, false),
        ("ult128", BinaryOp::Lt, false),
        ("ule128", BinaryOp::Le, false),
        ("ugt128", BinaryOp::Gt, false),
        ("uge128", BinaryOp::Ge, false),
        ("slt128", BinaryOp::Lt, true),
        ("sle128", BinaryOp::Le, true),
        ("sgt128", BinaryOp::Gt, true),
        ("sge128", BinaryOp::Ge, true),
    ] {
        with_speed_cx(|cx, stmts| {
            let e = cmp_limbs(cx, stmts, op, signed, a(), b());
            fns.push(emit_fn(fname, &ab, cx, stmts, e));
        });
    }
    for (fname, signed) in [("ucmp128", false), ("scmp128", true)] {
        with_speed_cx(|cx, stmts| {
            let e = three_way_ordering_limbs(cx, stmts, signed, a(), b(), OrderingExprs::signs());
            fns.push(emit_fn(fname, &ab, cx, stmts, e));
        });
    }
    let js = fns.join("\n");
    let script = format!(
        r#"{NODE_LIMB_HELPERS}
{js}
const vals = [
  0n, 1n, 0x7fffffffn, 0x80000000n, 0xffffffffn,
  0x00000000_80000000_00000000_00000000n,
  0x00000000_ffffffff_80000000_80000000n,
  0x7fffffff_ffffffff_ffffffff_ffffffffn,
  0x80000000_00000000_00000000_00000000n,
  0x80000000_80000000_80000000_80000000n,
  0xffffffff_00000000_00000000_00000000n,
  0xffffffff_7fffffff_ffffffff_ffffffffn,
  0xffffffff_80000000_00000000_00000000n,
  0xffffffff_ffffffff_ffffffff_ffffffffn,
];
for (const av of vals) {{
  const al = toLimbs(av), sa = BigInt.asIntN(128, av);
  for (const bv of vals) {{
    const bl = toLimbs(bv), sb = BigInt.asIntN(128, bv);
    if (eq128(...al, ...bl) !== (av === bv)) throw new Error("eq");
    if (ne128(...al, ...bl) !== (av !== bv)) throw new Error("ne");
    if (ult128(...al, ...bl) !== (av < bv)) throw new Error("ult");
    if (ule128(...al, ...bl) !== (av <= bv)) throw new Error("ule");
    if (ugt128(...al, ...bl) !== (av > bv)) throw new Error("ugt");
    if (uge128(...al, ...bl) !== (av >= bv)) throw new Error("uge");
    if (slt128(...al, ...bl) !== (sa < sb)) throw new Error(`slt ${{sa}} vs ${{sb}}`);
    if (sle128(...al, ...bl) !== (sa <= sb)) throw new Error(`sle ${{sa}} vs ${{sb}}`);
    if (sgt128(...al, ...bl) !== (sa > sb)) throw new Error(`sgt ${{sa}} vs ${{sb}}`);
    if (sge128(...al, ...bl) !== (sa >= sb)) throw new Error(`sge ${{sa}} vs ${{sb}}`);
    const uexp = av < bv ? -1 : av > bv ? 1 : 0;
    const sexp = sa < sb ? -1 : sa > sb ? 1 : 0;
    if (ucmp128(...al, ...bl) !== uexp) throw new Error("ucmp");
    if (scmp128(...al, ...bl) !== sexp) throw new Error("scmp");
  }}
}}"#
    );
    run_node("cmp_and_three_way_ordering_signed_and_unsigned", &script);
}

#[test]
fn mul_128x128_and_widening_64x64_in_node() {
    let mut full_js = String::new();
    let mut wide64_js = String::new();
    with_speed_cx(|cx, stmts| {
        let r = mul_limbs(
            cx,
            stmts,
            I128LimbsExpr::from_names(["a0", "a1", "a2", "a3"]),
            I128LimbsExpr::from_names(["b0", "b1", "b2", "b3"]),
        );
        full_js = emit_fn(
            "mul128",
            &["a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3"],
            cx,
            stmts,
            jsast::array(r.into_array().to_vec()),
        );
    });
    with_speed_cx(|cx, stmts| {
        let r = mul_limbs(
            cx,
            stmts,
            I128LimbsExpr::new([
                Int32Expr::ident("a0"),
                Int32Expr::ident("a1"),
                Int32Expr::zero(),
                Int32Expr::zero(),
            ]),
            I128LimbsExpr::new([
                Int32Expr::ident("b0"),
                Int32Expr::ident("b1"),
                Int32Expr::zero(),
                Int32Expr::zero(),
            ]),
        );
        wide64_js = emit_fn(
            "mul64to128",
            &["a0", "a1", "b0", "b1"],
            cx,
            stmts,
            jsast::array(r.into_array().to_vec()),
        );
    });
    assert!(
        !full_js.contains("BigInt") && !wide64_js.contains("BigInt"),
        "128-bit mul must emit zero BigInt:\n{full_js}\n{wide64_js}"
    );
    assert_eq!(
        wide64_js.matches("Math.imul").count(),
        16,
        "widening u64*u64->u128 must emit exactly 16 Math.imul calls:\n{wide64_js}"
    );

    let script = format!(
        r#"{NODE_LIMB_HELPERS}
{full_js}
{wide64_js}
const edges = [
  0n, 1n, 2n, 3n, 65535n, 65536n, 0x7fffffffn, 0x80000000n, 0xffffffffn,
  0x1_00000000n, 0xffffffff_ffffffffn, 0x1_00000000_00000000n,
  0x7fffffff_ffffffff_ffffffff_ffffffffn, 0x80000000_00000000_00000000_00000000n,
  0xffffffff_ffffffff_ffffffff_ffffffffn, 0xfedcba98_76543210_01234567_89abcdefn,
];
for (const a of edges) {{
  const al = toLimbs(a);
  for (const b of edges) {{
    const bl = toLimbs(b);
    const r = mul128(...al, ...bl);
    checkInt32Limbs(r, "mul128");
    const exp = BigInt.asUintN(128, a * b);
    if (fromLimbsU(r) !== exp) throw new Error(`mul128 mismatch ${{a}} * ${{b}}`);
  }}
}}
const edges64 = [0n, 1n, 65535n, 65536n, 0xffffffffn, 0x1_00000000n, 0x7fffffff_ffffffffn, 0x80000000_00000000n, 0xffffffff_ffffffffn];
for (const a of edges64) {{
  const [a0, a1] = toLimbs(a);
  for (const b of edges64) {{
    const [b0, b1] = toLimbs(b);
    const r = mul64to128(a0, a1, b0, b1);
    checkInt32Limbs(r, "mul64to128");
    if (fromLimbsU(r) !== a * b) throw new Error(`mul64to128 mismatch ${{a}} * ${{b}}`);
  }}
}}
let s = 0x9e3779b97f4a7c15_123456789abcdef0n;
const next128 = () => {{
  s = BigInt.asUintN(128, s * 0x2360ed051fc65da44385df649fccf645n + 1n);
  return s;
}};
for (let i = 0; i < 1000; i++) {{
  const a = next128(), b = next128();
  const r = mul128(...toLimbs(a), ...toLimbs(b));
  checkInt32Limbs(r, "rng_mul128");
  if (fromLimbsU(r) !== BigInt.asUintN(128, a * b)) throw new Error(`rng mul128 ${{i}}`);
}}"#
    );
    run_node("mul_128x128_and_widening_64x64", &script);
}

#[test]
fn shifts_rotates_and_bit_ops_0_to_127_and_masked_in_node() {
    let a = || I128LimbsExpr::from_names(["a0", "a1", "a2", "a3"]);
    let ak = ["a0", "a1", "a2", "a3", "k"];
    let a4 = ["a0", "a1", "a2", "a3"];
    let mut fns = Vec::new();
    with_speed_cx(|cx, stmts| {
        let r = shl_limbs(cx, stmts, a(), jsast::id("k"));
        fns.push(emit_fn(
            "shl128",
            &ak,
            cx,
            stmts,
            jsast::array(r.into_array().to_vec()),
        ));
    });
    with_speed_cx(|cx, stmts| {
        let r = shr_limbs(cx, stmts, false, a(), jsast::id("k"));
        fns.push(emit_fn(
            "ushr128",
            &ak,
            cx,
            stmts,
            jsast::array(r.into_array().to_vec()),
        ));
    });
    with_speed_cx(|cx, stmts| {
        let r = shr_limbs(cx, stmts, true, a(), jsast::id("k"));
        fns.push(emit_fn(
            "sshr128",
            &ak,
            cx,
            stmts,
            jsast::array(r.into_array().to_vec()),
        ));
    });
    with_speed_cx(|cx, stmts| {
        let r = rotate_limbs(cx, stmts, true, a(), jsast::id("k"));
        fns.push(emit_fn(
            "rotl128",
            &ak,
            cx,
            stmts,
            jsast::array(r.into_array().to_vec()),
        ));
    });
    with_speed_cx(|cx, stmts| {
        let r = rotate_limbs(cx, stmts, false, a(), jsast::id("k"));
        fns.push(emit_fn(
            "rotr128",
            &ak,
            cx,
            stmts,
            jsast::array(r.into_array().to_vec()),
        ));
    });
    for name in ["bswap", "bitreverse"] {
        with_speed_cx(|cx, stmts| {
            let r = bit_permute_limbs(cx, stmts, name, a());
            fns.push(emit_fn(
                name,
                &a4,
                cx,
                stmts,
                jsast::array(r.into_array().to_vec()),
            ));
        });
    }
    for name in ["ctlz", "cttz", "ctpop"] {
        with_speed_cx(|cx, stmts| {
            let e = bit_count_intrinsic_limbs(cx, stmts, name, a());
            fns.push(emit_fn(name, &a4, cx, stmts, e));
        });
    }
    // Also test constant shifts at 0, 1, 31, 32, 33, 64, 95, 96, 127.
    for k in [0, 1, 31, 32, 33, 64, 95, 96, 127] {
        with_speed_cx(|cx, stmts| {
            let r = shl_limbs(cx, stmts, a(), jsast::num(f64::from(k)));
            fns.push(emit_fn(
                &format!("shl_c{k}"),
                &a4,
                cx,
                stmts,
                jsast::array(r.into_array().to_vec()),
            ));
        });
        with_speed_cx(|cx, stmts| {
            let r = shr_limbs(cx, stmts, false, a(), jsast::num(f64::from(k)));
            fns.push(emit_fn(
                &format!("ushr_c{k}"),
                &a4,
                cx,
                stmts,
                jsast::array(r.into_array().to_vec()),
            ));
        });
        with_speed_cx(|cx, stmts| {
            let r = shr_limbs(cx, stmts, true, a(), jsast::num(f64::from(k)));
            fns.push(emit_fn(
                &format!("sshr_c{k}"),
                &a4,
                cx,
                stmts,
                jsast::array(r.into_array().to_vec()),
            ));
        });
    }
    let js = fns.join("\n");
    assert!(
        !js.contains("BigInt"),
        "bitwise/shift ops must emit zero BigInt:\n{js}"
    );
    let script = format!(
        r#"{NODE_LIMB_HELPERS}
{js}
const vals = [
  0n, 1n, 0x80000000n, 0xffffffffn, 0x80000000_00000000_00000000_00000000n,
  0xffffffff_ffffffff_ffffffff_ffffffffn, 0x01234567_89abcdef_fedcba98_76543210n,
];
const shifts = [...Array.from({{length: 128}}, (_, i) => i), 128, 129, 160, 255, -1];
for (const v of vals) {{
  const vl = toLimbs(v), sv = BigInt.asIntN(128, v);
  for (const k of shifts) {{
    const m = BigInt(k & 127);
    const l = shl128(...vl, k);
    checkInt32Limbs(l, `shl128(${{k}})`);
    if (fromLimbsU(l) !== BigInt.asUintN(128, v << m)) throw new Error(`shl ${{v}} << ${{k}}`);

    const ur = ushr128(...vl, k);
    checkInt32Limbs(ur, `ushr128(${{k}})`);
    if (fromLimbsU(ur) !== (v >> m)) throw new Error(`ushr ${{v}} >> ${{k}}`);

    const sr = sshr128(...vl, k);
    checkInt32Limbs(sr, `sshr128(${{k}})`);
    if (fromLimbsS(sr) !== (sv >> m)) throw new Error(`sshr ${{sv}} >> ${{k}}`);

    const rl = rotl128(...vl, k);
    checkInt32Limbs(rl, `rotl128(${{k}})`);
    const expRl = m === 0n ? v : BigInt.asUintN(128, (v << m) | (v >> (128n - m)));
    if (fromLimbsU(rl) !== expRl) throw new Error(`rotl ${{v}} ${{k}}`);

    const rr = rotr128(...vl, k);
    checkInt32Limbs(rr, `rotr128(${{k}})`);
    const expRr = m === 0n ? v : BigInt.asUintN(128, (v >> m) | (v << (128n - m)));
    if (fromLimbsU(rr) !== expRr) throw new Error(`rotr ${{v}} ${{k}}`);
  }}
  for (const k of [0, 1, 31, 32, 33, 64, 95, 96, 127]) {{
    const m = BigInt(k);
    const lc = eval(`shl_c${{k}}`)(...vl);
    checkInt32Limbs(lc, `shl_c${{k}}`);
    if (fromLimbsU(lc) !== BigInt.asUintN(128, v << m)) throw new Error(`shl_c${{k}}`);
    const uc = eval(`ushr_c${{k}}`)(...vl);
    checkInt32Limbs(uc, `ushr_c${{k}}`);
    if (fromLimbsU(uc) !== (v >> m)) throw new Error(`ushr_c${{k}}`);
    const sc = eval(`sshr_c${{k}}`)(...vl);
    checkInt32Limbs(sc, `sshr_c${{k}}`);
    if (fromLimbsS(sc) !== (sv >> m)) throw new Error(`sshr_c${{k}}`);
  }}
  // bswap / bitreverse / ctlz / cttz / ctpop
  let expSwap = 0n;
  for (let b = 0n; b < 16n; b++) expSwap = (expSwap << 8n) | ((v >> (b * 8n)) & 0xffn);
  if (fromLimbsU(bswap(...vl)) !== expSwap) throw new Error(`bswap ${{v}}`);
  let expRev = 0n;
  for (let i = 0n; i < 128n; i++) expRev = (expRev << 1n) | ((v >> i) & 1n);
  if (fromLimbsU(bitreverse(...vl)) !== expRev) throw new Error(`bitreverse ${{v}}`);
  let lz = 0;
  for (let i = 127n; i >= 0n; i--) {{ if ((v >> i) & 1n) break; lz++; }}
  if (ctlz(...vl) !== lz) throw new Error(`ctlz ${{v}}`);
  let tz = 0;
  for (let i = 0n; i < 128n; i++) {{ if ((v >> i) & 1n) break; tz++; }}
  if (cttz(...vl) !== tz) throw new Error(`cttz ${{v}}`);
  let pop = 0;
  for (let i = 0n; i < 128n; i++) if ((v >> i) & 1n) pop++;
  if (ctpop(...vl) !== pop) throw new Error(`ctpop ${{v}}`);
}}"#
    );
    run_node("shifts_rotates_and_bit_ops", &script);
}

#[test]
fn parallel_4lane_phi_swap_and_cycle_safe_assign_in_node() {
    // 1. Direct 4-way cycle in `emit_assign_limbs` (`[x0,x1,x2,x3] = [x1,x2,x3,x0]`).
    let mut rot_js = String::new();
    with_speed_cx(|cx, stmts| {
        emit_assign_limbs(
            cx,
            stmts,
            ["x0", "x1", "x2", "x3"],
            I128LimbsExpr::from_names(["x1", "x2", "x3", "x0"]),
        );
        rot_js = emit_fn(
            "rot4",
            &["x0", "x1", "x2", "x3"],
            cx,
            stmts,
            jsast::array(vec![
                jsast::id("x0"),
                jsast::id("x1"),
                jsast::id("x2"),
                jsast::id("x3"),
            ]),
        );
    });

    // 2. Loop-carried 128-bit Phi swap: `for _ in 0..n { (a, b) = (b, a + b); } return a;`
    let interns = test_interns();
    let mut b = FuncBuilder::new(item(50), sig(vec![U32], U128));
    let n = b.param(U32, NO_ORIGIN);
    let entry = FuncBuilder::ENTRY;
    let hdr = b.block();
    let body = b.block();
    let exit = b.block();

    let z0 = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W128,
        }),
        U128,
        NO_ORIGIN,
    );
    let o1 = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: mires_object::jir::types::IntWidth::W128,
        }),
        U128,
        NO_ORIGIN,
    );
    let i0 = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    b.terminate(entry, RTerm::Goto(BlockTarget::new(hdr, vec![z0, o1, i0])));

    let a_phi = b.block_param(hdr, U128, NO_ORIGIN);
    let b_phi = b.block_param(hdr, U128, NO_ORIGIN);
    let i_phi = b.block_param(hdr, U32, NO_ORIGIN);
    let cond = b.op(
        hdr,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: i_phi,
            r: n,
            ty: U32,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.terminate(
        hdr,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::new(1, BlockTarget::bare(body))],
            default: BlockTarget::bare(exit),
        },
    );

    let sum = b.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: a_phi,
            r: b_phi,
            ty: U128,
        },
        U128,
        NO_ORIGIN,
    );
    let one_u = b.op(
        body,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: mires_object::jir::types::IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let next_i = b.op(
        body,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: i_phi,
            r: one_u,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    // Notice `b_phi -> a_phi` and `sum -> b_phi` exercises multi-lane parallel Phi edge copies!
    b.terminate(
        body,
        RTerm::Goto(BlockTarget::new(hdr, vec![b_phi, sum, next_i])),
    );
    b.terminate(exit, RTerm::Return(Some(a_phi)));

    let fib_js = lower_fn("fib128", &b.finish(), &interns, Profile::ReleaseSpeed);
    assert!(
        !fib_js.contains("BigInt.asUintN(128"),
        "fib128 loop must run in pure Int32 limbs:\n{fib_js}"
    );
    let script = format!(
        r#"{rot_js}
{fib_js}
const r = rot4(10, 20, 30, 40);
if (r.join(",") !== "20,30,40,10") throw new Error(`rot4 failed: ${{r}}`);
// F(180) = 18547707689471986212190138521399707760n (exceeds u64::MAX, fits in u128!)
let ea = 0n, eb = 1n;
for (let i = 0; i < 180; i++) [ea, eb] = [eb, ea + eb];
const got = fib128(180);
if (got !== ea) throw new Error(`fib128(180) got=${{got}} exp=${{ea}}`);"#
    );
    run_node("parallel_4lane_phi_swap_and_cycle_safe_assign", &script);
}

#[test]
fn es2018_bigint_hoisting_and_signed_elision_safety_in_node() {
    let interns = test_interns();
    let mut b = FuncBuilder::new(item(60), sig(vec![I128, I128], I128));
    let x = b.param(I128, NO_ORIGIN);
    let y = b.param(I128, NO_ORIGIN);
    let sum = b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: x,
            r: y,
            ty: I128,
        },
        I128,
        NO_ORIGIN,
    );
    let diff = b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Sub,
            l: x,
            r: y,
            ty: I128,
        },
        I128,
        NO_ORIGIN,
    );
    let mixed = b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::BitXor,
            l: sum,
            r: diff,
            ty: I128,
        },
        I128,
        NO_ORIGIN,
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(mixed)));
    let func = b.finish();

    let opts = Opts::default()
        .with_optimizer(OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let structured = structure::structure_raw(&func, &plan, &interns.types).expect("structure");
    let names = crate::lower::bigint::BigIntNames::allocate(&BTreeMap::new(), &[])
        .expect("empty program has no prefix collision");
    let summary = ItemSummary::synthetic_available(JsName::from("add_hoisted"), None);
    let body = Body::Function(FnBody {
        item: func.item,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: func.sig.clone(),
    });
    let js_name = JsName::new("add_hoisted".to_owned());
    let _plans_2 = crate::lower::WholeProgramPlans {
        items: crate::lower::js::host::EMPTY_ITEMS,
        drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
        vtables: &crate::lower::js::unsize::EMPTY_VTABLES,
        byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let _phase_2 = crate::lower::LoweringPhase::Final {
        abi: None,
        bigints: Some(&names),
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
    let mut lowered =
        function::lower_raw(&input, &func, &plan, structured.region, _phase_2).expect("lower");
    crate::lower::bigint::hoist(&mut lowered.decl, &names, &mut lowered.bigints);
    let js = jsast::stmt_to_string(&lowered.decl);
    // ES2018 safety: no raw `32n`/`64n`/`96n` BigInt literals when hoisting is active!
    assert!(
        !js.contains("32n") && !js.contains("64n") && !js.contains("96n"),
        "ES2018 hoisting must replace 32n/64n/96n with hoisted bindings:\n{js}"
    );
    assert!(
        lowered.bigints.contains("32")
            && lowered.bigints.contains("64")
            && lowered.bigints.contains("96"),
        "expected hoisted 32/64/96 BigInt constants: {:?}",
        lowered.bigints
    );

    // Soundness check: signed `into_bigint(true)` with `l3 == 0` elided MUST still treat `l2` as
    // unsigned (`>>> 0`) so bit 95 does not mis-sign a positive `i128` negative.
    let signed_elided = I128LimbsExpr::new([
        Int32Expr::lit(0),
        Int32Expr::lit(0),
        Int32Expr::ident("l2"),
        Int32Expr::zero(),
    ])
    .into_bigint(true)
    .into_expr();
    let elided_fn = jsast::stmt_to_string(&jsast::function(
        "pack_pos_i128",
        vec!["l2".to_owned()],
        vec![Stmt::Return(Some(signed_elided))],
    ));
    let script = format!(
        r#"{elided_fn}
const got = pack_pos_i128(-1);
const exp = 0xffffffff_00000000_00000000n;
if (got !== exp) throw new Error(`signed l3-elision mis-signed: got=${{got}} exp=${{exp}}`);"#
    );
    run_node("es2018_bigint_hoisting_and_signed_elision", &script);
}

#[test]
fn u64_carrying_mul_add_and_i64_coordination_in_node() {
    let mut interns = test_interns();
    let cma_sym = interns.intern_str("carrying_mul_add");

    // 1. `u64::carrying_mul_add(a, b, addend, carry) -> (u64, u64)`
    let mut bu = FuncBuilder::new(item(70), sig(vec![U64, U64, U64, U64], TUP_U64_U64));
    let (a, b, c, d) = (
        bu.param(U64, NO_ORIGIN),
        bu.param(U64, NO_ORIGIN),
        bu.param(U64, NO_ORIGIN),
        bu.param(U64, NO_ORIGIN),
    );
    let ru = bu.op(
        FuncBuilder::ENTRY,
        OpKind::Intrinsic {
            name: cma_sym,
            types: vec![U64, U64],
            fallback: None,
            args: vec![a, b, c, d],
            track_caller: CallerLocation::None,
        },
        TUP_U64_U64,
        NO_ORIGIN,
    );
    bu.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ru)));
    let js_u = lower_fn("cma_u64", &bu.finish(), &interns, Profile::ReleaseSpeed);

    // 2. `i64::carrying_mul_add(a, b, addend, carry) -> (u64, i64)`
    let mut bs = FuncBuilder::new(item(71), sig(vec![I64, I64, I64, I64], TUP_U64_I64));
    let (sa, sb, sc, sd) = (
        bs.param(I64, NO_ORIGIN),
        bs.param(I64, NO_ORIGIN),
        bs.param(I64, NO_ORIGIN),
        bs.param(I64, NO_ORIGIN),
    );
    let rs = bs.op(
        FuncBuilder::ENTRY,
        OpKind::Intrinsic {
            name: cma_sym,
            types: vec![I64, U64],
            fallback: None,
            args: vec![sa, sb, sc, sd],
            track_caller: CallerLocation::None,
        },
        TUP_U64_I64,
        NO_ORIGIN,
    );
    bs.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(rs)));
    let js_s = lower_fn("cma_i64", &bs.finish(), &interns, Profile::ReleaseSpeed);

    assert!(
        js_u.contains("Math.imul") && js_s.contains("Math.imul"),
        "carrying_mul_add must lower via Int32 4-limb arithmetic:\n{js_u}\n{js_s}"
    );
    assert!(
        !js_u.contains("BigInt.asUintN(128") && !js_s.contains("BigInt.asIntN(128"),
        "carrying_mul_add must avoid 128-bit BigInt ops:\n{js_u}\n{js_s}"
    );

    let script = format!(
        r#"{js_u}
{js_s}
const U64_MAX = (1n << 64n) - 1n;
const I64_MAX = (1n << 63n) - 1n;
const I64_MIN = -(1n << 63n);
const uvals = [0n, 1n, 0xffffffffn, 0x1_00000000n, 0xdeadbeefcafebaben, U64_MAX];
for (const a of uvals) for (const b of uvals) {{
  for (const [c, d] of [[0n, 0n], [U64_MAX, 0n], [U64_MAX, U64_MAX], [12345n, 67890n]]) {{
    const [lo, hi] = cma_u64(a, b, c, d);
    const full = a * b + c + d;
    if (lo !== BigInt.asUintN(64, full) || hi !== (full >> 64n)) {{
      throw new Error(`cma_u64 mismatch (${{a}},${{b}},${{c}},${{d}}): got [${{lo}},${{hi}}]`);
    }}
  }}
}}
const svals = [0n, 1n, -1n, I64_MIN, I64_MAX, -0x123456789abcdef0n, 0x123456789abcdef0n];
for (const a of svals) for (const b of svals) {{
  for (const [c, d] of [[0n, 0n], [I64_MAX, I64_MAX], [I64_MIN, I64_MIN], [-1n, 1n]]) {{
    const [lo, hi] = cma_i64(a, b, c, d);
    const full = a * b + c + d;
    if (lo !== BigInt.asUintN(64, full) || hi !== BigInt.asIntN(64, full >> 64n)) {{
      throw new Error(`cma_i64 mismatch (${{a}},${{b}},${{c}},${{d}}): got [${{lo}},${{hi}}]`);
    }}
  }}
}}"#
    );
    run_node("u64_carrying_mul_add", &script);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end RFC 8439 Poly1305 SSA builder and Node differential test"
)]
fn rfc8439_poly1305_128bit_mac_kernel_zero_bigints_in_node() {
    let interns = test_interns();
    // Signature: `(r_bytes: [u8;16], s_bytes: [u8;16], b0: [u8;16], b1: [u8;16], b2: [u8;16]) -> [u8;16]`
    let mut b = FuncBuilder::new(
        item(80),
        sig(
            vec![ARR_U8_16, ARR_U8_16, ARR_U8_16, ARR_U8_16, ARR_U8_16],
            ARR_U8_16,
        ),
    );
    let e = FuncBuilder::ENTRY;
    let r_bytes = b.param(ARR_U8_16, NO_ORIGIN);
    let s_bytes = b.param(ARR_U8_16, NO_ORIGIN);
    let b0 = b.param(ARR_U8_16, NO_ORIGIN);
    let b1 = b.param(ARR_U8_16, NO_ORIGIN);
    let b2 = b.param(ARR_U8_16, NO_ORIGIN);

    let c128 = |b: &mut FuncBuilder, bits: u128| {
        b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits,
                width: mires_object::jir::types::IntWidth::W128,
            }),
            U128,
            NO_ORIGIN,
        )
    };
    let c64 = |b: &mut FuncBuilder, bits: u64| {
        b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(bits),
                width: mires_object::jir::types::IntWidth::W64,
            }),
            U64,
            NO_ORIGIN,
        )
    };
    let c32 = |b: &mut FuncBuilder, bits: u32| {
        b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(bits),
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        )
    };
    let bin128 = |b: &mut FuncBuilder, op: BinaryOp, l: ValueId, r: ValueId| {
        b.op(e, OpKind::Binary { op, l, r, ty: U128 }, U128, NO_ORIGIN)
    };
    let bin64 = |b: &mut FuncBuilder, op: BinaryOp, l: ValueId, r: ValueId| {
        b.op(e, OpKind::Binary { op, l, r, ty: U64 }, U64, NO_ORIGIN)
    };
    let u64_to_u128 = |b: &mut FuncBuilder, v: ValueId| {
        b.op(
            e,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v,
                from: U64,
                to: U128,
            },
            U128,
            NO_ORIGIN,
        )
    };
    let u128_to_u64 = |b: &mut FuncBuilder, v: ValueId| {
        b.op(
            e,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v,
                from: U128,
                to: U64,
            },
            U64,
            NO_ORIGIN,
        )
    };
    let bytes_to_u128 = |b: &mut FuncBuilder, v: ValueId| {
        b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v,
                from: ARR_U8_16,
                to: U128,
            },
            U128,
            NO_ORIGIN,
        )
    };

    let sh64 = c32(&mut b, 64);
    let sh2 = c32(&mut b, 2);
    let r_raw = bytes_to_u128(&mut b, r_bytes);
    let clamp = c128(&mut b, 0x0fff_fffc_0fff_fffc_0fff_fffc_0fff_ffff);
    let r_clamped = bin128(&mut b, BinaryOp::BitAnd, r_raw, clamp);
    let r0 = u128_to_u64(&mut b, r_clamped);
    let r1_wide = bin128(&mut b, BinaryOp::Shr, r_clamped, sh64);
    let r1 = u128_to_u64(&mut b, r1_wide);
    let r1_div4 = bin64(&mut b, BinaryOp::Shr, r1, sh2);
    let s1 = bin64(&mut b, BinaryOp::Add, r1, r1_div4);

    let r0_w = u64_to_u128(&mut b, r0);
    let r1_w = u64_to_u128(&mut b, r1);
    let s1_w = u64_to_u128(&mut b, s1);

    let mut h0 = c64(&mut b, 0);
    let mut h1 = c64(&mut b, 0);
    let mut h2 = c64(&mut b, 0);

    for (blk, pad_bit) in [(b0, 1u64), (b1, 1u64), (b2, 0u64)] {
        let m = bytes_to_u128(&mut b, blk);
        let m0 = u128_to_u64(&mut b, m);
        let m1_wide = bin128(&mut b, BinaryOp::Shr, m, sh64);
        let m1 = u128_to_u64(&mut b, m1_wide);

        let h0_w = u64_to_u128(&mut b, h0);
        let m0_w = u64_to_u128(&mut b, m0);
        let t0 = bin128(&mut b, BinaryOp::Add, h0_w, m0_w);
        h0 = u128_to_u64(&mut b, t0);
        let c0 = bin128(&mut b, BinaryOp::Shr, t0, sh64);

        let h1_w = u64_to_u128(&mut b, h1);
        let m1_w = u64_to_u128(&mut b, m1);
        let t1a = bin128(&mut b, BinaryOp::Add, h1_w, m1_w);
        let t1 = bin128(&mut b, BinaryOp::Add, t1a, c0);
        h1 = u128_to_u64(&mut b, t1);
        let c1_wide = bin128(&mut b, BinaryOp::Shr, t1, sh64);
        let c1 = u128_to_u64(&mut b, c1_wide);
        let pad_c = c64(&mut b, pad_bit);
        let h2a = bin64(&mut b, BinaryOp::Add, h2, pad_c);
        h2 = bin64(&mut b, BinaryOp::Add, h2a, c1);

        // Multiply (h0 + h1*2^64 + h2*2^128) * (r0 + r1*2^64) mod (2^130 - 5)
        let h0_w = u64_to_u128(&mut b, h0);
        let h1_w = u64_to_u128(&mut b, h1);
        let h2_w = u64_to_u128(&mut b, h2);

        let p00 = bin128(&mut b, BinaryOp::Mul, h0_w, r0_w);
        let p1s = bin128(&mut b, BinaryOp::Mul, h1_w, s1_w);
        let d0 = bin128(&mut b, BinaryOp::Add, p00, p1s);

        let p01 = bin128(&mut b, BinaryOp::Mul, h0_w, r1_w);
        let p10 = bin128(&mut b, BinaryOp::Mul, h1_w, r0_w);
        let p2s = bin128(&mut b, BinaryOp::Mul, h2_w, s1_w);
        let d1a = bin128(&mut b, BinaryOp::Add, p01, p10);
        let d1b = bin128(&mut b, BinaryOp::Add, d1a, p2s);

        let d0_hi = bin128(&mut b, BinaryOp::Shr, d0, sh64);
        let d1 = bin128(&mut b, BinaryOp::Add, d1b, d0_hi);
        let d1_hi = bin128(&mut b, BinaryOp::Shr, d1, sh64);
        let p20 = bin128(&mut b, BinaryOp::Mul, h2_w, r0_w);
        let d2 = bin128(&mut b, BinaryOp::Add, p20, d1_hi);

        let h0_new = u128_to_u64(&mut b, d0);
        let h1_new = u128_to_u64(&mut b, d1);
        let d2_lo = u128_to_u64(&mut b, d2);
        let mask3 = c64(&mut b, 3);
        let h2_new = bin64(&mut b, BinaryOp::BitAnd, d2_lo, mask3);

        let red = bin128(&mut b, BinaryOp::Shr, d2, sh2);
        let red4 = bin128(&mut b, BinaryOp::Shl, red, sh2);
        let red5 = bin128(&mut b, BinaryOp::Add, red, red4);

        let h0_nw = u64_to_u128(&mut b, h0_new);
        let r_t0 = bin128(&mut b, BinaryOp::Add, h0_nw, red5);
        h0 = u128_to_u64(&mut b, r_t0);
        let r_c0 = bin128(&mut b, BinaryOp::Shr, r_t0, sh64);

        let h1_nw = u64_to_u128(&mut b, h1_new);
        let r_t1 = bin128(&mut b, BinaryOp::Add, h1_nw, r_c0);
        h1 = u128_to_u64(&mut b, r_t1);
        let r_c1_w = bin128(&mut b, BinaryOp::Shr, r_t1, sh64);
        let r_c1 = u128_to_u64(&mut b, r_c1_w);
        h2 = bin64(&mut b, BinaryOp::Add, h2_new, r_c1);
    }

    // Final full reduction mod (2^130 - 5): compute g = h + 5; if g >= 2^130 use g, else h.
    let five128 = c128(&mut b, 5);
    let h0_w = u64_to_u128(&mut b, h0);
    let gt0 = bin128(&mut b, BinaryOp::Add, h0_w, five128);
    let g0 = u128_to_u64(&mut b, gt0);
    let gc0 = bin128(&mut b, BinaryOp::Shr, gt0, sh64);
    let h1_w = u64_to_u128(&mut b, h1);
    let gt1 = bin128(&mut b, BinaryOp::Add, h1_w, gc0);
    let g1 = u128_to_u64(&mut b, gt1);
    let gc1_w = bin128(&mut b, BinaryOp::Shr, gt1, sh64);
    let gc1 = u128_to_u64(&mut b, gc1_w);
    let g2 = bin64(&mut b, BinaryOp::Add, h2, gc1);

    let four64 = c64(&mut b, 4);
    let ge4 = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::Ge,
            l: g2,
            r: four64,
            ty: U64,
        },
        BOOL,
        NO_ORIGIN,
    );
    let bb_use_g = b.block();
    let bb_use_h = b.block();
    let bb_join = b.block();
    b.terminate(
        e,
        RTerm::Switch {
            scrut: ge4,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::new(1, BlockTarget::bare(bb_use_g))],
            default: BlockTarget::bare(bb_use_h),
        },
    );
    b.terminate(
        bb_use_g,
        RTerm::Goto(BlockTarget::new(bb_join, vec![g0, g1])),
    );
    b.terminate(
        bb_use_h,
        RTerm::Goto(BlockTarget::new(bb_join, vec![h0, h1])),
    );

    let f0 = b.block_param(bb_join, U64, NO_ORIGIN);
    let f1 = b.block_param(bb_join, U64, NO_ORIGIN);
    let f0_w = b.op(
        bb_join,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: f0,
            from: U64,
            to: U128,
        },
        U128,
        NO_ORIGIN,
    );
    let f1_w = b.op(
        bb_join,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: f1,
            from: U64,
            to: U128,
        },
        U128,
        NO_ORIGIN,
    );
    let f1_hi = b.op(
        bb_join,
        OpKind::Binary {
            op: BinaryOp::Shl,
            l: f1_w,
            r: sh64,
            ty: U128,
        },
        U128,
        NO_ORIGIN,
    );
    let h_final = b.op(
        bb_join,
        OpKind::Binary {
            op: BinaryOp::BitOr,
            l: f0_w,
            r: f1_hi,
            ty: U128,
        },
        U128,
        NO_ORIGIN,
    );
    let s_val = b.op(
        bb_join,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: s_bytes,
            from: ARR_U8_16,
            to: U128,
        },
        U128,
        NO_ORIGIN,
    );
    let tag_u128 = b.op(
        bb_join,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: h_final,
            r: s_val,
            ty: U128,
        },
        U128,
        NO_ORIGIN,
    );
    let tag_bytes = b.op(
        bb_join,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: tag_u128,
            from: U128,
            to: ARR_U8_16,
        },
        ARR_U8_16,
        NO_ORIGIN,
    );
    b.terminate(bb_join, RTerm::Return(Some(tag_bytes)));

    let js = lower_fn(
        "poly1305_rfc8439",
        &b.finish(),
        &interns,
        Profile::ReleaseSpeed,
    );
    assert!(
        !js.contains("BigInt"),
        "RFC 8439 Poly1305 128-bit MAC kernel must emit ZERO BigInt operations:\n{js}"
    );

    let script = format!(
        r#"{js}
// RFC 8439 Section 2.5.2 official test vector:
const r = [0x85,0xd6,0xbe,0x78,0x57,0x55,0x6d,0x33,0x7f,0x44,0x52,0xfe,0x42,0xd5,0x06,0xa8];
const s = [0x01,0x03,0x80,0x8a,0xfb,0x0d,0xb2,0xfd,0x4a,0xbf,0xf6,0xaf,0x41,0x49,0xf5,0x1b];
const msg = Array.from("Cryptographic Forum Research Group", ch => ch.charCodeAt(0));
const b0 = msg.slice(0, 16);
const b1 = msg.slice(16, 32);
const b2 = [...msg.slice(32), 0x01, ...new Array(13).fill(0)];
const expected = [0xa8,0x06,0x1d,0xc1,0x30,0x51,0x36,0xc6,0xc2,0x2b,0x8b,0xaf,0x0c,0x01,0x27,0xa9];
const got = poly1305_rfc8439(r, s, b0, b1, b2);
const hex = a => a.map(x => x.toString(16).padStart(2, "0")).join("");
if (hex(got) !== hex(expected)) {{
  throw new Error(`RFC 8439 Poly1305 tag mismatch: got=${{hex(got)}} exp=${{hex(expected)}}`);
}}"#
    );
    run_node("rfc8439_poly1305_128bit_mac_kernel_zero_bigints", &script);
}

#[test]
fn carried_overflow_unary_bitwise_and_narrow_casts_in_node() {
    let interns = test_interns();
    // 1. Carried `AddWithOverflow` tuple: `let (sum, ovf) = a.overflowing_add(b); if ovf { !sum } else { -sum }`
    let mut b = FuncBuilder::new(item(90), sig(vec![U128, U128], U128));
    let e = FuncBuilder::ENTRY;
    let a = b.param(U128, NO_ORIGIN);
    let rhs = b.param(U128, NO_ORIGIN);
    let pair = b.op(
        e,
        OpKind::Binary {
            op: BinaryOp::AddWithOverflow,
            l: a,
            r: rhs,
            ty: U128,
        },
        TUP_U128_BOOL,
        NO_ORIGIN,
    );
    let sum = b.op(
        e,
        OpKind::Field {
            base: pair,
            variant: None,
            field: 0,
        },
        U128,
        NO_ORIGIN,
    );
    let ovf = b.op(
        e,
        OpKind::Field {
            base: pair,
            variant: None,
            field: 1,
        },
        BOOL,
        NO_ORIGIN,
    );
    let bb_ovf = b.block();
    let bb_ok = b.block();
    b.terminate(
        e,
        RTerm::Switch {
            scrut: ovf,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::new(1, BlockTarget::bare(bb_ovf))],
            default: BlockTarget::bare(bb_ok),
        },
    );
    let inverted = b.op(
        bb_ovf,
        OpKind::Unary {
            op: UnaryOp::Not,
            v: sum,
            ty: U128,
        },
        U128,
        NO_ORIGIN,
    );
    b.terminate(bb_ovf, RTerm::Return(Some(inverted)));
    let negated = b.op(
        bb_ok,
        OpKind::Unary {
            op: UnaryOp::Neg,
            v: sum,
            ty: U128,
        },
        U128,
        NO_ORIGIN,
    );
    b.terminate(bb_ok, RTerm::Return(Some(negated)));
    let js_ovf = lower_fn(
        "ovf_branch_128",
        &b.finish(),
        &interns,
        Profile::ReleaseSpeed,
    );
    assert!(
        !js_ovf.contains("BigInt.asUintN(128"),
        "carried 128-bit AddWithOverflow must lower in pure limbs:\n{js_ovf}"
    );

    // 2. Signed `i32 -> i128` widening, bitwise + pow2 div/rem, `[x; 16]` splat, and `i128 -> i32`.
    let mut b2 = FuncBuilder::new(item(91), sig(vec![I32, U8], I32));
    let e2 = FuncBuilder::ENTRY;
    let x32 = b2.param(I32, NO_ORIGIN);
    let byte = b2.param(U8, NO_ORIGIN);
    let x_wide = b2.op(
        e2,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: x32,
            from: I32,
            to: I128,
        },
        I128,
        NO_ORIGIN,
    );
    let rep = b2.op(
        e2,
        OpKind::Repeat { v: byte, count: 16 },
        ARR_U8_16,
        NO_ORIGIN,
    );
    let splat_u = b2.op(
        e2,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: rep,
            from: ARR_U8_16,
            to: U128,
        },
        U128,
        NO_ORIGIN,
    );
    let div16 = b2.op(
        e2,
        OpKind::Const(ConstTree::Scalar {
            bits: 16,
            width: mires_object::jir::types::IntWidth::W128,
        }),
        U128,
        NO_ORIGIN,
    );
    let q = b2.op(
        e2,
        OpKind::Binary {
            op: BinaryOp::Div,
            l: splat_u,
            r: div16,
            ty: U128,
        },
        U128,
        NO_ORIGIN,
    );
    let q_signed = b2.op(
        e2,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: q,
            from: U128,
            to: I128,
        },
        I128,
        NO_ORIGIN,
    );
    let mixed = b2.op(
        e2,
        OpKind::Binary {
            op: BinaryOp::BitXor,
            l: x_wide,
            r: q_signed,
            ty: I128,
        },
        I128,
        NO_ORIGIN,
    );
    let out32 = b2.op(
        e2,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: mixed,
            from: I128,
            to: I32,
        },
        I32,
        NO_ORIGIN,
    );
    b2.terminate(e2, RTerm::Return(Some(out32)));
    let js_narrow = lower_fn(
        "splat_div_cast_i32",
        &b2.finish(),
        &interns,
        Profile::ReleaseSpeed,
    );
    assert!(
        !js_narrow.contains("BigInt") && !js_narrow.contains("Uint8Array"),
        "i32/byte-splat/pow2-div/i32 roundtrip must emit zero BigInt and zero Uint8Array:\n{js_narrow}"
    );

    // 3. Direct `bitwise_limbs` unit check.
    let bw = bitwise_limbs(
        JsBinOp::BitAnd,
        I128LimbsExpr::literal(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210),
        I128LimbsExpr::literal(0x00ff_00ff_00ff_00ff_00ff_00ff_00ff_00ff),
    );
    assert_eq!(
        bw.const_u128(),
        Some(0x0023_0067_00ab_00ef_00dc_0098_0054_0010)
    );

    let script = format!(
        r#"{js_ovf}
{js_narrow}
const U128_MAX = (1n << 128n) - 1n;
for (const [a, b] of [[0n, 0n], [5n, 7n], [U128_MAX, 1n], [U128_MAX, U128_MAX], [1n << 96n, U128_MAX]]) {{
  const sum = BigInt.asUintN(128, a + b);
  const ovf = (a + b) > U128_MAX;
  const exp = ovf ? BigInt.asUintN(128, ~sum) : BigInt.asUintN(128, -sum);
  const got = ovf_branch_128(a, b);
  if (got !== exp) throw new Error(`ovf_branch_128(${{a}},${{b}}): got=${{got}} exp=${{exp}}`);
}}
for (const x of [0, 1, -1, -2147483648, 2147483647, 0x12345678]) {{
  for (const byte of [0, 1, 0x5a, 0xff]) {{
    const splat = BigInt(byte) * 0x01010101010101010101010101010101n;
    const exp = Number(BigInt.asIntN(32, BigInt(x) ^ (splat >> 4n)));
    const got = splat_div_cast_i32(x, byte);
    if (got !== exp) throw new Error(`splat_div_cast_i32(${{x}},${{byte}}): got=${{got}} exp=${{exp}}`);
  }}
}}"#
    );
    run_node("carried_overflow_unary_bitwise_and_narrow_casts", &script);
}
