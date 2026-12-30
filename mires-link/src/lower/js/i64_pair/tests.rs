use std::collections::BTreeSet;

use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};
use mires_object::item::JsName;
use mires_object::jir::types::TypeId;
use mires_object::opts::Profile;

use super::super::ptr::SlotParts;
use super::super::value::OrderingExprs;
use super::super::JsCx;
use super::bitwise::{fold_bit_or_i32, fold_cond_i32, fold_shl, fold_shr_signed};
use super::*;
use mires_jir_ssa::repr::{FuncBuilder, RTerm};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
use mires_object::jir::summary::ItemSummary;
use mires_object::opts::Opts;

fn with_cx(f: impl FnOnce(&mut JsCx<'_>, &mut Vec<Stmt>)) {
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 1,
        },
        Signature {
            abi: AbiSignature {
                parameters: 0,
                spread: None,
                caller_location: false,
                inline: mires_object::jir::semantic::InlineHint::None,
            },
            arguments: Vec::new(),
            result: TypeId(1),
        },
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let func = b.finish();
    let interns = Interns::new();
    let opts = Opts::default();
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(mires_object::item::JsName::from("test"), None);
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

#[test]
fn typed_carriers_are_zero_cost_and_preserve_pair_bigint_round_trips() {
    assert_eq!(
        std::mem::size_of::<Int32Expr>(),
        std::mem::size_of::<Expr>()
    );
    assert_eq!(
        std::mem::size_of::<BigIntExpr>(),
        std::mem::size_of::<Expr>()
    );

    let lit = I64PairExpr::literal(0xDEAD_BEEF_CAFE_BABEu128);
    assert_eq!(lit.const_u64(), Some(0xDEAD_BEEF_CAFE_BABEu64));
    assert!(!lit.is_zero());
    assert!(!lit.is_one());
    assert!(I64PairExpr::zero().is_zero());
    assert!(I64PairExpr::literal(1).is_one());
    assert_eq!(lit.lo.const_val(), Some(0xCAFE_BABEu32 as i32));
    assert_eq!(lit.hi.const_val(), Some(0xDEAD_BEEFu32 as i32));

    let big_u = I64PairExpr::from_names("lo", "hi").into_bigint(false);
    let big_s = I64PairExpr::from_names("lo", "hi").into_bigint(true);
    assert_eq!(
        jsast::expr_to_string(&big_u.into_expr()),
        "BigInt(hi >>> 0) << 32n | BigInt(lo >>> 0)"
    );
    assert_eq!(
        jsast::expr_to_string(&big_s.into_expr()),
        "BigInt(hi) << 32n | BigInt(lo >>> 0)"
    );

    let unpacked = BigIntExpr::from_bigint(jsast::id("b")).unpack_to_pair();
    assert_eq!(
        jsast::expr_to_string(unpacked.lo.as_expr()),
        "Number(BigInt.asIntN(32, b)) | 0"
    );
    assert_eq!(
        jsast::expr_to_string(unpacked.hi.as_expr()),
        "Number(BigInt.asIntN(32, b >> 32n)) | 0"
    );

    with_cx(|cx, stmts| {
        let sum = add_pair(
            cx,
            stmts,
            I64PairExpr::literal(0x0000_0001_FFFF_FFFF),
            I64PairExpr::literal(1),
        );
        assert_eq!(sum.const_u64(), Some(0x0000_0002_0000_0000));
        assert!(stmts.is_empty());

        let dynamic_big = BigIntExpr::from_bigint(jsast::call(jsast::id("get_big"), Vec::new()));
        assert!(!dynamic_big.is_trivial());
        let pair = dynamic_big.materialize_and_unpack(cx, stmts);
        assert_eq!(stmts.len(), 1);
        assert!(jsast::expr_to_string(pair.lo.as_expr()).contains("BigInt.asIntN(32"));
        assert!(jsast::expr_to_string(pair.hi.as_expr()).contains(">> 32n"));
    });
}

#[test]
fn shl_shr_rotate_peepholes_fold_zero_lanes_and_one_u64_bitmask() {
    with_cx(|cx, stmts| {
        // 1u64 << f (byteset bitmask in TwoWaySearcher): no `0 <<` and no `1 >>> 1`
        let (lo, hi) = shl_pair(cx, stmts, I64PairExpr::literal(1), jsast::id("f")).into_pair();
        let lo_s = jsast::expr_to_string(&lo);
        let hi_s = jsast::expr_to_string(&hi);
        assert!(
            !lo_s.contains("0 <<") && !hi_s.contains("0 <<"),
            "{lo_s} / {hi_s}"
        );
        assert!(!hi_s.contains(">>> 1"), "{hi_s}");

        // (v, 0) << 8: no `0 << 8 |`
        let v0 = || I64PairExpr::new(Int32Expr::ident("v"), Int32Expr::zero());
        let (lo8, hi8) = shl_pair(cx, stmts, v0(), jsast::num(8.0)).into_pair();
        assert_eq!(jsast::expr_to_string(&lo8), "v << 8");
        assert_eq!(jsast::expr_to_string(&hi8), "v >>> 24");

        // (v, 0) >>> k (unsigned dynamic shift): folds hi to 0 and keeps | 0 on lo
        let (rlo, rhi) = shr_pair(cx, stmts, false, v0(), jsast::id("k")).into_pair();
        let rlo_s = jsast::expr_to_string(&rlo);
        assert!(!rlo_s.contains("0 <<"), "{rlo_s}");
        assert!(
            rlo_s.contains("| 0"),
            "dynamic u32>>>k must stay Int32: {rlo_s}"
        );
        assert_eq!(jsast::expr_to_string(&rhi), "0");

        // rotate_left((v, 0), 8): folds zero lane terms away
        let (rot_lo, rot_hi) = rotate_pair(cx, stmts, true, v0(), jsast::num(8.0)).into_pair();
        assert_eq!(jsast::expr_to_string(&rot_lo), "v << 8");
        assert_eq!(jsast::expr_to_string(&rot_hi), "v >>> 24");
    });
}

#[test]
fn peepholes_preserve_impure_call_operands() {
    let bump = |tag: f64| jsast::call(jsast::id("bump"), vec![jsast::num(tag)]);
    let stmts_contain = |stmts: &[Stmt], needle: &str| {
        stmts.iter().any(|s| match s {
            Stmt::ExprStmt(e) | Stmt::Let(_, Some(e)) | Stmt::Const(_, e) => {
                jsast::expr_to_string(e).contains(needle)
            }
            _ => false,
        })
    };

    // 0u64 << call(), 0u64 >> call(), 0i64 >> call(), rotate_pair(0, call())
    with_cx(|cx, stmts| {
        let (lo, hi) = shl_pair(cx, stmts, I64PairExpr::zero(), bump(1.0)).into_pair();
        assert_eq!(jsast::expr_to_string(&lo), "0");
        assert_eq!(jsast::expr_to_string(&hi), "0");
        assert!(stmts_contain(stmts, "bump(1)"), "{stmts:?}");
    });
    with_cx(|cx, stmts| {
        let (lo, hi) = shr_pair(cx, stmts, false, I64PairExpr::zero(), bump(2.0)).into_pair();
        assert_eq!(jsast::expr_to_string(&lo), "0");
        assert_eq!(jsast::expr_to_string(&hi), "0");
        assert!(stmts_contain(stmts, "bump(2)"), "{stmts:?}");
    });
    with_cx(|cx, stmts| {
        let (lo, hi) = shr_pair(cx, stmts, true, I64PairExpr::zero(), bump(3.0)).into_pair();
        assert_eq!(jsast::expr_to_string(&lo), "0");
        assert_eq!(jsast::expr_to_string(&hi), "0");
        assert!(stmts_contain(stmts, "bump(3)"), "{stmts:?}");
    });
    with_cx(|cx, stmts| {
        let (lo, hi) = rotate_pair(cx, stmts, true, I64PairExpr::zero(), bump(4.0)).into_pair();
        assert_eq!(jsast::expr_to_string(&lo), "0");
        assert_eq!(jsast::expr_to_string(&hi), "0");
        assert!(stmts_contain(stmts, "bump(4)"), "{stmts:?}");
    });

    // Constant shifts dropping one lane (`k >= 32`) & `0u64 * call()`
    with_cx(|cx, stmts| {
        let (lo, hi) = shl_pair(
            cx,
            stmts,
            I64PairExpr::new(
                Int32Expr::from_i32(bump(5.0)),
                Int32Expr::from_i32(bump(6.0)),
            ),
            jsast::num(32.0),
        )
        .into_pair();
        assert!(stmts_contain(stmts, "bump(5)"), "{stmts:?}");
        assert!(stmts_contain(stmts, "bump(6)"), "{stmts:?}");
        assert_eq!(jsast::expr_to_string(&lo), "0");
        assert!(!jsast::expr_to_string(&hi).is_empty());
    });
    with_cx(|cx, stmts| {
        let (lo, hi) = shr_pair(
            cx,
            stmts,
            false,
            I64PairExpr::new(
                Int32Expr::from_i32(bump(7.0)),
                Int32Expr::from_i32(bump(8.0)),
            ),
            jsast::num(40.0),
        )
        .into_pair();
        assert!(stmts_contain(stmts, "bump(7)"), "{stmts:?}");
        assert!(stmts_contain(stmts, "bump(8)"), "{stmts:?}");
        assert_eq!(jsast::expr_to_string(&hi), "0");
        assert!(jsast::expr_to_string(&lo).contains(">>> 8"));
    });
    with_cx(|cx, stmts| {
        let (lo, hi) = mul_pair(
            cx,
            stmts,
            I64PairExpr::zero(),
            I64PairExpr::new(
                Int32Expr::from_i32(bump(9.0)),
                Int32Expr::from_i32(bump(10.0)),
            ),
        )
        .settle(cx, stmts)
        .into_pair();
        assert_eq!(jsast::expr_to_string(&lo), "0");
        assert_eq!(jsast::expr_to_string(&hi), "0");
        assert!(stmts_contain(stmts, "bump(9)"), "{stmts:?}");
        assert!(stmts_contain(stmts, "bump(10)"), "{stmts:?}");
    });

    // Pure expression helpers: fold_bit_or_i32, fold_shl, fold_shr_signed, fold_cond_i32, bitwise_pair
    let bor = fold_bit_or_i32(Int32Expr::lit(-1), Int32Expr::from_i32(bump(11.0)));
    assert!(
        jsast::expr_to_string(bor.as_expr()).contains("bump(11)"),
        "{bor:?}"
    );
    let fshl = fold_shl(Int32Expr::lit(0), Int32Expr::from_i32(bump(12.0)));
    assert!(
        jsast::expr_to_string(fshl.as_expr()).contains("bump(12)"),
        "{fshl:?}"
    );
    let fshr = fold_shr_signed(Int32Expr::lit(-1), Int32Expr::from_i32(bump(13.0)));
    assert!(
        jsast::expr_to_string(fshr.as_expr()).contains("bump(13)"),
        "{fshr:?}"
    );
    let fcond = fold_cond_i32(bump(14.0), Int32Expr::lit(0), Int32Expr::lit(0));
    assert!(
        jsast::expr_to_string(fcond.as_expr()).contains("bump(14)"),
        "{fcond:?}"
    );
    let (and_lo, and_hi) = bitwise_pair(
        JsBinOp::BitAnd,
        I64PairExpr::zero(),
        I64PairExpr::new(
            Int32Expr::from_i32(bump(15.0)),
            Int32Expr::from_i32(bump(16.0)),
        ),
    )
    .into_pair();
    assert!(jsast::expr_to_string(&and_lo).contains("bump(15)"));
    assert!(jsast::expr_to_string(&and_hi).contains("bump(16)"));
    let (or_lo, or_hi) = bitwise_pair(
        JsBinOp::BitOr,
        I64PairExpr::new(Int32Expr::lit(-1), Int32Expr::lit(-1)),
        I64PairExpr::new(
            Int32Expr::from_i32(bump(17.0)),
            Int32Expr::from_i32(bump(18.0)),
        ),
    )
    .into_pair();
    assert!(jsast::expr_to_string(&or_lo).contains("bump(17)"));
    assert!(jsast::expr_to_string(&or_hi).contains("bump(18)"));
}

#[test]
fn div_rem_pair_folds_constants_and_pow2_and_dispatches_specialized_helpers() {
    with_cx(|cx, stmts| {
        // Compile-time constant fold
        let (lo, hi) = div_rem_pair(
            cx,
            stmts,
            true,
            false,
            I64PairExpr::literal((-100i64) as u64 as u128),
            I64PairExpr::literal(7u128),
        )
        .settle(cx, stmts)
        .into_pair();
        assert_eq!(const_i32(&lo), Some(-14));
        assert_eq!(const_i32(&hi), Some(-1));

        // Unsigned power-of-two div & rem strength-reduce inline (zero helper calls)
        let (qlo, qhi) = div_rem_pair(
            cx,
            stmts,
            false,
            false,
            I64PairExpr::from_names("al", "ah"),
            I64PairExpr::literal(16u128),
        )
        .settle(cx, stmts)
        .into_pair();
        assert!(!jsast::expr_to_string(&qlo).contains("$__mires_i64_"));
        assert_eq!(jsast::expr_to_string(&qhi), "ah >>> 4");

        let (rlo, rhi) = div_rem_pair(
            cx,
            stmts,
            false,
            true,
            I64PairExpr::from_names("al", "ah"),
            I64PairExpr::literal(16u128),
        )
        .settle(cx, stmts)
        .into_pair();
        assert_eq!(jsast::expr_to_string(&rlo), "al & 15");
        assert_eq!(jsast::expr_to_string(&rhi), "0");

        // Dynamic divisor dispatches to monomorphic 4-arg helpers
        stmts.clear();
        div_rem_pair(
            cx,
            stmts,
            true,
            false,
            I64PairExpr::from_names("al", "ah"),
            I64PairExpr::from_names("bl", "bh"),
        )
        .discard(stmts);
        let s0 = jsast::stmt_to_string(&stmts[0]);
        assert!(
            s0.contains("$__mires_i64_sdiv(al, ah, bl, bh)"),
            "expected specialized sdiv: {s0}"
        );

        stmts.clear();
        div_rem_pair(
            cx,
            stmts,
            false,
            true,
            I64PairExpr::from_names("al", "ah"),
            I64PairExpr::from_names("bl", "bh"),
        )
        .discard(stmts);
        let s1 = jsast::stmt_to_string(&stmts[0]);
        assert!(
            s1.contains("$__mires_i64_urem(al, ah, bl, bh)"),
            "expected specialized urem: {s1}"
        );
    });
}

#[test]
fn div_and_divrem_helpers_are_bit_exact_and_es2018_valid_in_node() {
    let referenced: BTreeSet<JsName> = [
        HELPER_DIV,
        HELPER_DIVREM,
        HELPER_SDIV,
        HELPER_UDIV,
        HELPER_SREM,
        HELPER_UREM,
        HELPER_SDIVREM,
        HELPER_UDIVREM,
    ]
    .into_iter()
    .map(|n| JsName::new(n.to_owned()))
    .collect();
    let items = needed_helper_items(&referenced, &BTreeSet::new());
    let preamble: String = items
        .iter()
        .map(|it| it.js.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !preamble.contains("BigInt"),
        "i64 div/divrem helpers must be BigInt-free:\n{preamble}"
    );
    // Verify co-location of shared statics with all specialized writers.
    let hi = items
        .iter()
        .find(|it| it.name.as_str() == HELPER_HI)
        .expect("HELPER_HI");
    let hi_refs: BTreeSet<&str> = hi.refs.iter().map(|r| r.as_str()).collect();
    for w in [
        HELPER_DIV,
        HELPER_DIVREM,
        HELPER_SDIV,
        HELPER_UDIV,
        HELPER_SREM,
        HELPER_UREM,
        HELPER_SDIVREM,
        HELPER_UDIVREM,
    ] {
        assert!(hi_refs.contains(w), "HELPER_HI missing writer ref {w}");
    }
    let rl = items
        .iter()
        .find(|it| it.name.as_str() == HELPER_RL)
        .expect("HELPER_RL");
    let rl_refs: BTreeSet<&str> = rl.refs.iter().map(|r| r.as_str()).collect();
    for w in [HELPER_DIVREM, HELPER_SDIVREM, HELPER_UDIVREM] {
        assert!(rl_refs.contains(w), "HELPER_RL missing writer ref {w}");
    }

    // Verify ES2018 syntax (no BigInt literals `123n`, no `??`, no `?.`) and exhaustive
    // bit-exactness across all 8 helpers in Node.
    assert!(
        !preamble.contains("?.") && !preamble.contains("??"),
        "helpers must remain ES2018 compatible"
    );
    let script = format!(
        r#"{preamble}
function checkI32(v, label) {{
  if (typeof v !== "number" || (v | 0) !== v || Object.is(v, -0)) {{
throw new Error("non-normalized i32 for " + label + ": " + String(v));
  }}
}}
function toPair(x) {{
  return [Number(BigInt.asIntN(32, x)), Number(BigInt.asIntN(32, x >> 32n))];
}}
function fromPair(lo, hi, signed) {{
  const h = signed ? BigInt(hi) : BigInt(hi >>> 0);
  return (h << 32n) | BigInt(lo >>> 0);
}}
const signedEdges = [
  0n, 1n, -1n, 2n, -2n, 3n, -3n, 7n, -7n, 10n, -10n, 16n, -16n, 255n, -255n, 256n, -256n,
  2097151n, -2097151n, 2097152n, -2097152n, 2097153n, -2097153n,
  0x7fffffffn, -0x7fffffffn, -0x80000000n, 0x80000000n, 0x80000001n, -0x80000001n,
  0xffffffffn, -0xffffffffn, 0x100000000n, -0x100000000n, 0x100000001n, -0x100000001n,
  (1n << 52n) - 1n, 1n << 52n, (1n << 53n) - 1n, 1n << 53n, (1n << 53n) + 1n,
  -(1n << 53n), -((1n << 53n) - 1n), -((1n << 53n) + 1n),
  0x4000000000000000n, -0x4000000000000000n,
  0x7fffffffffffffffn, -0x7fffffffffffffffn, -0x8000000000000000n,
];
const unsignedEdges = [
  0n, 1n, 2n, 3n, 4n, 7n, 8n, 10n, 16n, 32n, 36n, 255n, 256n,
  2097151n, 2097152n, 2097153n,
  0x7fffffffn, 0x80000000n, 0x80000001n, 0xffffffffn,
  0x100000000n, 0x100000001n,
  (1n << 52n) - 1n, (1n << 53n) - 1n, 1n << 53n, (1n << 53n) + 1n,
  0x4000000000000001n, 0x8000000000000000n, 0x8000000000000001n,
  0xfffffffffffffffen, 0xffffffffffffffffn,
];
for (let p = 0; p < 64; p++) unsignedEdges.push(1n << BigInt(p));

function verifyCase(signed, a, b) {{
  if (b === 0n) return;
  if (signed && a === -0x8000000000000000n && b === -1n) return;
  const [al, ah] = toPair(a);
  const [bl, bh] = toPair(b);
  const expQ = a / b;
  const expR = a % b;

  // 1. Generic HELPER_DIV
  const qLo1 = $__mires_i64_div(al, ah, bl, bh, signed, false);
  const qHi1 = $__mires_i64_hi;
  checkI32(qLo1, "div qLo"); checkI32(qHi1, "div qHi");
  if (fromPair(qLo1, qHi1, signed) !== expQ) {{
throw new Error(`div mismatch (${{signed}}) ${{a}} / ${{b}}: got ${{fromPair(qLo1, qHi1, signed)}} exp ${{expQ}}`);
  }}
  const rLo1 = $__mires_i64_div(al, ah, bl, bh, signed, true);
  const rHi1 = $__mires_i64_hi;
  checkI32(rLo1, "rem rLo"); checkI32(rHi1, "rem rHi");
  if (fromPair(rLo1, rHi1, signed) !== expR) {{
throw new Error(`rem mismatch (${{signed}}) ${{a}} % ${{b}}: got ${{fromPair(rLo1, rHi1, signed)}} exp ${{expR}}`);
  }}

  // 2. Specialized sdiv/udiv & srem/urem
  const qLo2 = signed ? $__mires_i64_sdiv(al, ah, bl, bh) : $__mires_i64_udiv(al, ah, bl, bh);
  const qHi2 = $__mires_i64_hi;
  checkI32(qLo2, "spec div qLo"); checkI32(qHi2, "spec div qHi");
  if (fromPair(qLo2, qHi2, signed) !== expQ) {{
throw new Error(`spec div mismatch (${{signed}}) ${{a}} / ${{b}}: got ${{fromPair(qLo2, qHi2, signed)}} exp ${{expQ}}`);
  }}
  const rLo2 = signed ? $__mires_i64_srem(al, ah, bl, bh) : $__mires_i64_urem(al, ah, bl, bh);
  const rHi2 = $__mires_i64_hi;
  checkI32(rLo2, "spec rem rLo"); checkI32(rHi2, "spec rem rHi");
  if (fromPair(rLo2, rHi2, signed) !== expR) {{
throw new Error(`spec rem mismatch (${{signed}}) ${{a}} % ${{b}}: got ${{fromPair(rLo2, rHi2, signed)}} exp ${{expR}}`);
  }}

  // 3. Generic HELPER_DIVREM & specialized sdivrem/udivrem
  for (const [tag, fn] of [
["divrem", (x, y, z, w) => $__mires_i64_divrem(x, y, z, w, signed)],
["spec_divrem", signed ? $__mires_i64_sdivrem : $__mires_i64_udivrem],
  ]) {{
const dql = fn(al, ah, bl, bh);
const dqh = $__mires_i64_hi, drl = $__mires_i64_rl, drh = $__mires_i64_rh;
checkI32(dql, tag + " ql"); checkI32(dqh, tag + " qh");
checkI32(drl, tag + " rl"); checkI32(drh, tag + " rh");
if (fromPair(dql, dqh, signed) !== expQ || fromPair(drl, drh, signed) !== expR) {{
  throw new Error(`${{tag}} mismatch (${{signed}}) ${{a}} /% ${{b}}: got (${{fromPair(dql, dqh, signed)}}, ${{fromPair(drl, drh, signed)}}) exp (${{expQ}}, ${{expR}})`);
}}
  }}
}}

for (const a of signedEdges) for (const b of signedEdges) verifyCase(true, a, b);
for (const a of unsignedEdges) for (const b of unsignedEdges) verifyCase(false, a, b);

// Deterministic pseudo-random fuzz across 32-bit, 53-bit, small-divisor, and full 64-bit regimes
let s = 0x13579bdf;
const rnd32 = () => (s = (Math.imul(s, 1664525) + 1013904223) | 0);
for (let i = 0; i < 4000; i++) {{
  const regime = i & 3;
  let al = rnd32(), ah = rnd32(), bl = rnd32(), bh = rnd32();
  if (regime === 0) {{ ah = al >> 31; bh = bl >> 31; }}
  else if (regime === 1) {{ ah >>= 11; bh >>= 11; }}
  else if (regime === 2) {{ bh = 0; bl = (bl & 0x1fffff) + 1; }}
  const sa = fromPair(al, ah, true), sb = fromPair(bl, bh, true);
  verifyCase(true, sa, sb);
  const ua = fromPair(al, ah, false), ub = fromPair(bl, bh, false);
  verifyCase(false, ua, ub);
}}
"#
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node must run i64 div/divrem verification");
    assert!(
        out.status.success(),
        "i64 div/divrem Node verification failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn with_speed_cx(f: impl FnOnce(&mut JsCx<'_>, &mut Vec<Stmt>)) {
    let mut b = FuncBuilder::new(
        ItemId {
            definition: mires_object::jir::semantic::DefinitionId {
                crate_id: 0,
                local_hash: 1,
            },
            instantiation: 0,
        },
        Signature {
            abi: AbiSignature {
                parameters: 0,
                spread: None,
                caller_location: false,
                inline: mires_object::jir::semantic::InlineHint::None,
            },
            arguments: Vec::new(),
            result: TypeId(1),
        },
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let func = b.finish();
    let interns = Interns::new();
    let opts = mires_object::opts::Opts::default()
        .with_optimizer(mires_object::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(mires_object::item::JsName::from("test"), None);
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

#[test]
fn inline_mul_pair_is_spill_free_and_bit_exact_in_node() {
    let mut full_js = String::new();
    let mut lo32_js = String::new();
    with_speed_cx(|cx, stmts| {
        let (lo, hi) = mul_pair(
            cx,
            stmts,
            I64PairExpr::from_names("al", "ah"),
            I64PairExpr::from_names("bl", "bh"),
        )
        .settle(cx, stmts)
        .into_pair();
        let mut body = vec![jsast::lets(
            cx.temps().into_iter().map(|t| (t, None)).collect(),
        )];
        body.extend(std::mem::take(stmts));
        body.push(Stmt::Return(Some(jsast::array(vec![lo, hi]))));
        full_js = jsast::stmt_to_string(&jsast::function(
            "mul64",
            vec!["al".into(), "ah".into(), "bl".into(), "bh".into()],
            body,
        ));

        // Zero high halves (`foldhash` u32*u32 -> u64): no `ah`/`bh` imul terms!
        let (lo2, hi2) = mul_pair(
            cx,
            stmts,
            I64PairExpr::new(Int32Expr::ident("al"), Int32Expr::zero()),
            I64PairExpr::new(Int32Expr::ident("bl"), Int32Expr::zero()),
        )
        .settle(cx, stmts)
        .into_pair();
        let mut body2 = vec![jsast::lets(
            cx.temps().into_iter().map(|t| (t, None)).collect(),
        )];
        body2.extend(std::mem::take(stmts));
        body2.push(Stmt::Return(Some(jsast::array(vec![lo2, hi2]))));
        lo32_js = jsast::stmt_to_string(&jsast::function(
            "mul32to64",
            vec!["al".into(), "bl".into()],
            body2,
        ));
    });

    assert!(
        !full_js.contains(HELPER_MUL) && !full_js.contains(HELPER_HI),
        "inline mul_pair must not call HELPER_MUL or spill HELPER_HI:\n{full_js}"
    );
    assert!(
        !full_js.contains("& 65535"),
        "exact 2-op mul_pair must not emit 16-bit split masks:\n{full_js}"
    );
    assert!(
        !lo32_js.contains(HELPER_MUL) && !lo32_js.contains(HELPER_HI),
        "zero-hi mul_pair must inline cleanly:\n{lo32_js}"
    );
    assert_eq!(
        lo32_js.matches("Math.imul").count(),
        1,
        "widening u32*u32->u64 mul_pair must emit exactly 1 Math.imul:\n{lo32_js}"
    );

    let script = format!(
        r#"{full_js}
{lo32_js}
const toPair = x => [Number(BigInt.asIntN(32, x)), Number(BigInt.asIntN(32, x >> 32n))];
const fromPair = (lo, hi) => (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
const checkInt32 = (v, label) => {{
  if (typeof v !== "number" || (v | 0) !== v || Object.is(v, -0)) {{
    throw new Error(`${{label}} not normalized Int32: ${{v}}`);
  }}
}};
const edges64 = [
  0n, 1n, 2n, 3n, 5n, 7n,
  65534n, 65535n, 65536n, 65537n,
  0x1fffffn, 0x200000n, 0x200001n,
  0x3ffffffn, 0x4000000n, 0x4000001n,
  0x7ffffffen, 0x7fffffffn, 0x80000000n, 0x80000001n,
  0xfffffffen, 0xffffffffn,
  0x100000000n, 0x100000001n, 0x1ffffffffn,
  0x1fffffffffffffn, 0x20000000000000n, 0x20000000000001n,
  0x7ffffffffffffffen, 0x7fffffffffffffffn,
  0x8000000000000000n, 0x8000000000000001n,
  0xfffffffffffffffen, 0xffffffffffffffffn,
  0x9e3779b97f4a7c15n, 0xfffeffff0001ffffn, 0xfedcba9876543210n,
];
for (const a of edges64) {{
  for (const b of edges64) {{
    const [al, ah] = toPair(a), [bl, bh] = toPair(b);
    const [rl, rh] = mul64(al, ah, bl, bh);
    checkInt32(rl, "mul64.lo");
    checkInt32(rh, "mul64.hi");
    const exp = BigInt.asUintN(64, a * b);
    if (fromPair(rl, rh) !== exp) {{
      throw new Error(`mul64 mismatch ${{a}} * ${{b}}: got ${{fromPair(rl, rh)}} exp ${{exp}}`);
    }}
  }}
}}
const edges32 = [
  0n, 1n, 2n, 3n, 65535n, 65536n,
  0x1fffffn, 0x200000n, 0x3ffffffn, 0x4000000n,
  0x5a827999n, 0x7ffffffen, 0x7fffffffn,
  0x80000000n, 0x80000001n, 0xb504f333n, 0xb504f334n,
  0xfffffffen, 0xffffffffn,
];
for (const a of edges32) {{
  for (const b of edges32) {{
    const [rl, rh] = mul32to64(Number(BigInt.asIntN(32, a)), Number(BigInt.asIntN(32, b)));
    checkInt32(rl, "mul32to64.lo");
    checkInt32(rh, "mul32to64.hi");
    if (fromPair(rl, rh) !== a * b) throw new Error(`mul32to64 mismatch ${{a}} * ${{b}}`);
  }}
}}
// Near-2^53 boundary stress around P = A * B = 2^53 +/- delta and PRNG sweep.
let rng = 0x123456789abcdef0n;
const next64 = () => {{
  rng = BigInt.asUintN(64, rng * 6364136223846793005n + 1442695040888963407n);
  return rng;
}};
for (let i = 0; i < 4000; i++) {{
  const a = next64(), b = next64();
  const [al, ah] = toPair(a), [bl, bh] = toPair(b);
  const [rl, rh] = mul64(al, ah, bl, bh);
  checkInt32(rl, "rng.lo");
  checkInt32(rh, "rng.hi");
  const exp = BigInt.asUintN(64, a * b);
  if (fromPair(rl, rh) !== exp) throw new Error(`rng mul64 mismatch ${{a}} * ${{b}}`);
  const [wl, wh] = mul32to64(al, bl);
  checkInt32(wl, "rng32.lo");
  checkInt32(wh, "rng32.hi");
  const exp32 = BigInt(al >>> 0) * BigInt(bl >>> 0);
  if (fromPair(wl, wh) !== exp32) throw new Error(`rng mul32to64 mismatch ${{al >>> 0}} * ${{bl >>> 0}}`);
}}"#
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node must run");
    assert!(
        out.status.success(),
        "inline mul_pair Node test failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn small_const_div_rem_pair_is_bit_exact_in_node() {
    // Compile-time small positive constant divisors (`10` and boundary `2_097_151 = 2^21 - 1`).
    let mut div10_js = String::new();
    let mut rem10_js = String::new();
    let mut divmax_js = String::new();
    let mut remmax_js = String::new();
    with_speed_cx(|cx, stmts| {
        let mut emit_const_div = |name: &str, v: u128, is_rem: bool| -> String {
            let (lo, hi) = div_rem_pair(
                cx,
                stmts,
                false,
                is_rem,
                I64PairExpr::from_names("al", "ah"),
                I64PairExpr::literal(v),
            )
            .settle(cx, stmts)
            .into_pair();
            let mut body = vec![jsast::lets(
                cx.temps().into_iter().map(|t| (t, None)).collect(),
            )];
            body.extend(std::mem::take(stmts));
            body.push(Stmt::Return(Some(jsast::array(vec![lo, hi]))));
            jsast::stmt_to_string(&jsast::function(name, vec!["al".into(), "ah".into()], body))
        };
        div10_js = emit_const_div("udiv10", 10, false);
        rem10_js = emit_const_div("urem10", 10, true);
        divmax_js = emit_const_div("udivmax", 2_097_151, false);
        remmax_js = emit_const_div("uremmax", 2_097_151, true);
    });
    assert!(
        !div10_js.contains(HELPER_UDIV)
            && !rem10_js.contains(HELPER_UREM)
            && !divmax_js.contains(HELPER_UDIV)
            && !remmax_js.contains(HELPER_UREM),
        "small const udiv/urem must inline:\n{div10_js}\n{rem10_js}\n{divmax_js}\n{remmax_js}"
    );

    let script = format!(
        r#"{div10_js}
{rem10_js}
{divmax_js}
{remmax_js}
const toPair = x => [Number(BigInt.asIntN(32, x)), Number(BigInt.asIntN(32, x >> 32n))];
const fromPair = (lo, hi, s) => ((s ? BigInt(hi) : BigInt(hi >>> 0)) << 32n) | BigInt(lo >>> 0);
const uEdges = [
  0n, 1n, 2n, 10n, 0x7fffffffn, 0x80000000n, 0xffffffffn, 0x100000000n,
  0xffffffffn * 2097151n - 1n, 0xffffffffn * 2097151n,
  0x80000001n * 2097151n - 1n, 0x80000000n * 2097151n - 1n,
  0xffffffffffffffffn
];
for (const a of uEdges) {{
  const [al, ah] = toPair(a);
  const [q10l, q10h] = udiv10(al, ah);
  const [r10l, r10h] = urem10(al, ah);
  if (fromPair(q10l, q10h, false) !== a / 10n || fromPair(r10l, r10h, false) !== a % 10n) {{
throw new Error(`div10 mismatch on ${{a}}`);
  }}
  const [qml, qmh] = udivmax(al, ah);
  const [rml, rmh] = uremmax(al, ah);
  if (fromPair(qml, qmh, false) !== a / 2097151n || fromPair(rml, rmh, false) !== a % 2097151n) {{
throw new Error(`divmax mismatch on ${{a}}`);
  }}
}}"#
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node must run");
    assert!(
        out.status.success(),
        "small const div/rem Node test failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn bool_to_i32_always_emits_branchless_i32_wrap() {
    let cond = jsast::binary(
        JsBinOp::Lt,
        jsast::u32_wrap(jsast::id("a")),
        jsast::u32_wrap(jsast::id("b")),
    );
    assert_eq!(
        jsast::expr_to_string(Int32Expr::from_bool(cond).as_expr()),
        "a >>> 0 < b >>> 0 | 0"
    );
    assert_eq!(
        jsast::expr_to_string(Int32Expr::from_bool(jsast::id("flag")).as_expr()),
        "flag | 0"
    );
    assert_eq!(
        jsast::expr_to_string(Int32Expr::from_bool(Expr::Bool(true)).as_expr()),
        "1"
    );
    assert_eq!(
        jsast::expr_to_string(Int32Expr::from_bool(Expr::Bool(false)).as_expr()),
        "0"
    );
}

mod workstream_b_tests {
    use std::collections::BTreeSet;

    use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
    use mires_jir_ssa::repr::{
        Func, FuncBuilder, OpKind, Proj, RAssertMessage, RTerm, Root, ValueId,
    };
    use mires_jsast::jsast::{self, Expr};
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, FnBody,
        InlineHint, ItemId, Signature, TypeId,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntRepr, JsFacts, LayoutFacts, PointerForm,
        TypeDescriptor, TypeKind,
    };
    use mires_object::opts::{OptimizerConfig, Opts, Profile};

    use mires_jir_ssa::repr::{RBlockId, RCallee};
    use mires_object::jir::semantic::CastKind;

    use super::super::*;
    use crate::lower::js::JsCx;
    use crate::lower::{fuse, js::function, structure, LowerInput};

    const NO_ORIGIN: OriginId = OriginId(0);
    const UNIT: TypeId = TypeId(1);
    const BOOL: TypeId = TypeId(2);
    const USIZE: TypeId = TypeId(3);
    const U64: TypeId = TypeId(4);
    const I64: TypeId = TypeId(5);
    const REF_U64: TypeId = TypeId(6);
    const MUT_U64: TypeId = TypeId(7);
    const ARR_U64_16: TypeId = TypeId(8);
    const REF_ARR16: TypeId = TypeId(9);
    const MUT_ARR16: TypeId = TypeId(10);
    const STRUCT_U64: TypeId = TypeId(11);
    const ARR_U64_4: TypeId = TypeId(12);
    const MUT_ARR4: TypeId = TypeId(13);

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

    fn int_desc(id: TypeId, signed: bool, bits: u32, _repr: IntRepr) -> TypeDescriptor {
        let width = mires_object::jir::types::IntWidth::from_bits(bits).unwrap();
        let mut d = base_desc(
            id,
            TypeKind::Integer { signed, width },
            u64::from(width.bytes()),
        );
        d.js.shape = mires_object::jir::types::JsShape::Int(IntFacts { signed, width });
        d
    }

    fn ref_desc(id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm) -> TypeDescriptor {
        let mut d = base_desc(id, TypeKind::Reference { pointee, mutable }, 4);
        d.js.shape = mires_object::jir::types::JsShape::Pointer(form);
        d
    }

    fn array_desc(id: TypeId, element: TypeId, length: u64) -> TypeDescriptor {
        let mut d = base_desc(id, TypeKind::Array { element, length }, length * 8);
        d.js.is_indirect = true;
        d.js.needs_clone = true;
        d.js.shape = mires_object::jir::types::JsShape::PositionalFields(
            mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: element,
                offset: 0,
            }]),
        );
        d
    }

    fn test_interns() -> Interns {
        let mut interns = Interns::new();
        let f_val = interns.intern_str("val");
        let f_out = interns.intern_str("out");
        let s_name = interns.intern_str("PairBox");
        interns.intern_type(base_desc(UNIT, TypeKind::Tuple(Vec::new()), 0));
        interns.intern_type(base_desc(BOOL, TypeKind::Bool, 1));
        interns.intern_type(int_desc(USIZE, false, 32, IntRepr::Number));
        interns.intern_type(int_desc(U64, false, 64, IntRepr::BigInt));
        interns.intern_type(int_desc(I64, true, 64, IntRepr::BigInt));
        interns.intern_type(ref_desc(REF_U64, U64, false, PointerForm::Slot));
        interns.intern_type(ref_desc(MUT_U64, U64, true, PointerForm::Slot));
        interns.intern_type(array_desc(ARR_U64_16, U64, 16));
        interns.intern_type(ref_desc(REF_ARR16, ARR_U64_16, false, PointerForm::Thin));
        interns.intern_type(ref_desc(MUT_ARR16, ARR_U64_16, true, PointerForm::Thin));
        let fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(f_val),
                ty: U64,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_out),
                ty: U64,
                offset: 8,
            },
        ];
        let mut st = base_desc(
            STRUCT_U64,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 999,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_name,
                    fields: mires_object::index_vec::IndexVec::from(fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            16,
        );
        st.js.is_indirect = true;
        st.js.needs_clone = true;
        interns.intern_type(st);
        interns.intern_type(array_desc(ARR_U64_4, U64, 4));
        interns.intern_type(ref_desc(MUT_ARR4, ARR_U64_4, true, PointerForm::Thin));
        interns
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
        let item = function::lower_raw(
            &input,
            func,
            &plan,
            structured.region,
            crate::lower::LoweringPhase::SizeProbe,
        )
        .unwrap_or_else(|d| panic!("lowering `{name}` declined: {d}"));
        jsast::stmt_to_string(&item.decl)
    }

    fn helper_preamble(names: &[&str]) -> String {
        let refs: BTreeSet<JsName> = names.iter().map(|n| JsName::new((*n).to_owned())).collect();
        needed_helper_items(&refs, &BTreeSet::new())
            .into_iter()
            .map(|item| item.js)
            .collect::<Vec<_>>()
            .join("\n")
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

    fn u64_const(b: &mut FuncBuilder, bb: RBlockId, v: u64) -> ValueId {
        b.op(
            bb,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(v),
                width: mires_object::jir::types::IntWidth::W64,
            }),
            U64,
            NO_ORIGIN,
        )
    }

    fn usize_const(b: &mut FuncBuilder, bb: RBlockId, v: u32) -> ValueId {
        b.op(
            bb,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(v),
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        )
    }

    fn direct_call(
        b: &mut FuncBuilder,
        bb: RBlockId,
        callee_item: ItemId,
        link_name: mires_object::jir::interns::StrId,
        args: Vec<ValueId>,
        ret: TypeId,
    ) -> ValueId {
        b.op(
            bb,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: callee_item,
                    link_name,
                },
                args,
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            ret,
            NO_ORIGIN,
        )
    }

    #[test]
    fn bigint_native_passthrough_elides_unpack_and_repack_end_to_end() {
        let mut interns = test_interns();
        let sink_sym = interns.intern_str("sink_u64");
        let get_sym = interns.intern_str("get_u64");

        // Function 1: BigInt-native end-to-end across load, call, block param join, store & return.
        let mut b = FuncBuilder::new(item(1), sig(vec![BOOL, STRUCT_U64, U64], U64));
        let flag = b.param(BOOL, NO_ORIGIN);
        let st = b.param(STRUCT_U64, NO_ORIGIN);
        let p = b.param(U64, NO_ORIGIN);
        let bb_then = b.block();
        let bb_else = b.block();
        let bb_join = b.block();
        let joined = b.block_param(bb_join, U64, NO_ORIGIN);
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: flag,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, bb_then)],
                default: BlockTarget::bare(bb_else),
            },
        );
        let loaded = b.op(
            bb_then,
            OpKind::Field {
                base: st,
                variant: None,
                field: 0,
            },
            U64,
            NO_ORIGIN,
        );
        b.terminate(
            bb_then,
            RTerm::Goto(BlockTarget::new(bb_join, vec![loaded])),
        );
        let from_call = direct_call(&mut b, bb_else, item(2), get_sym, vec![p], U64);
        b.terminate(
            bb_else,
            RTerm::Goto(BlockTarget::new(bb_join, vec![from_call])),
        );
        let _ = direct_call(&mut b, bb_join, item(3), sink_sym, vec![joined], UNIT);
        b.effect(
            bb_join,
            OpKind::SetField {
                base: st,
                variant: None,
                field: 1,
                v: joined,
            },
            NO_ORIGIN,
        );
        b.terminate(bb_join, RTerm::Return(Some(joined)));
        let func_native = b.finish();
        let js_native = lower_fn("passthrough", &func_native, &interns, Profile::ReleaseSpeed);

        assert!(
            !js_native.contains("asIntN") && !js_native.contains("<< 32n"),
            "BigInt-native passthrough must emit zero unpack/repack:\n{js_native}"
        );

        // Function 2 (negative): arithmetic forces (lo, hi) pair lowering.
        let mut b2 = FuncBuilder::new(item(4), sig(vec![U64], U64));
        let x = b2.param(U64, NO_ORIGIN);
        let one = u64_const(&mut b2, FuncBuilder::ENTRY, 1);
        let sum = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: x,
                r: one,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b2.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sum)));
        let js_arith = lower_fn("add_one", &b2.finish(), &interns, Profile::ReleaseSpeed);
        assert!(
            js_arith.contains("asIntN"),
            "arithmetic on BigInt param should still unpack to (lo, hi) pair:\n{js_arith}"
        );

        let script = format!(
            r#"let seen = null;
function sink_u64(v) {{ seen = v; }}
function get_u64(v) {{ return v; }}
{js_native}
{js_arith}
const obj = {{ val: 0x123456789abcdef0n, out: 0n }};
const r1 = passthrough(true, obj, 0xffffffffffffffffn);
if (r1 !== 0x123456789abcdef0n || seen !== r1 || obj.out !== r1) throw new Error("branch1");
const r2 = passthrough(false, obj, 0xffffffffffffffffn);
if (r2 !== 0xffffffffffffffffn || seen !== r2 || obj.out !== r2) throw new Error("branch2");
if (add_one(0xffffffffn) !== 0x100000000n) throw new Error("add_one");"#
        );
        run_node("bigint_native_passthrough", &script);
    }

    fn build_divrem_func(
        id: u64,
        ty: TypeId,
        rem_first: bool,
        const_divisor: Option<u64>,
        different_rhs: bool,
        intervening_call: Option<mires_object::jir::interns::StrId>,
    ) -> Func {
        let mut args = vec![ty];
        if const_divisor.is_none() {
            args.push(ty);
        }
        if different_rhs {
            args.push(ty);
        }
        let mut b = FuncBuilder::new(item(id), sig(args, ty));
        let a = b.param(ty, NO_ORIGIN);
        let rhs1 = match const_divisor {
            Some(c) => b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(c),
                    width: mires_object::jir::types::IntWidth::W64,
                }),
                ty,
                NO_ORIGIN,
            ),
            None => b.param(ty, NO_ORIGIN),
        };
        let rhs2 = if different_rhs {
            b.param(ty, NO_ORIGIN)
        } else {
            rhs1
        };
        let op1 = if rem_first {
            BinaryOp::Rem
        } else {
            BinaryOp::Div
        };
        let op2 = if rem_first {
            BinaryOp::Div
        } else {
            BinaryOp::Rem
        };
        let v1 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: op1,
                l: a,
                r: rhs1,
                ty,
            },
            ty,
            NO_ORIGIN,
        );
        if let Some(sym) = intervening_call {
            let _ = direct_call(&mut b, FuncBuilder::ENTRY, item(99), sym, Vec::new(), UNIT);
        } else {
            // Intervening non-clobbering assert (models MIR's DivisionByZero/RemainderByZero check).
            let ok = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: mires_object::jir::types::IntWidth::W8,
                }),
                BOOL,
                NO_ORIGIN,
            );
            b.effect(
                FuncBuilder::ENTRY,
                OpKind::Assert {
                    cond: ok,
                    expected: true,
                    msg: RAssertMessage::DivisionByZero(a),
                    track_caller: CallerLocation::None,
                },
                NO_ORIGIN,
            );
        }
        let v2 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: op2,
                l: a,
                r: rhs2,
                ty,
            },
            ty,
            NO_ORIGIN,
        );
        let (q, r) = if rem_first { (v2, v1) } else { (v1, v2) };
        let combined = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: q,
                r,
                ty,
            },
            ty,
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(combined)));
        b.finish()
    }

    #[test]
    fn same_block_div_rem_fusion_emits_single_helper_and_is_bit_exact() {
        let mut interns = test_interns();
        let clobber_sym = interns.intern_str("may_clobber");

        let js_u_dr = lower_fn(
            "u_div_rem",
            &build_divrem_func(10, U64, false, None, false, None),
            &interns,
            Profile::ReleaseSpeed,
        );
        let js_u_rd = lower_fn(
            "u_rem_div",
            &build_divrem_func(11, U64, true, None, false, None),
            &interns,
            Profile::ReleaseSpeed,
        );
        let js_s_rd = lower_fn(
            "s_rem_div",
            &build_divrem_func(12, I64, true, None, false, None),
            &interns,
            Profile::ReleaseSpeed,
        );
        let js_10k_speed = lower_fn(
            "u_10k_speed",
            &build_divrem_func(13, U64, true, Some(10_000), false, None),
            &interns,
            Profile::ReleaseSpeed,
        );
        let js_10k_size = lower_fn(
            "u_10k_size",
            &build_divrem_func(14, U64, true, Some(10_000), false, None),
            &interns,
            Profile::ReleaseSize,
        );
        let js_diff = lower_fn(
            "u_diff_rhs",
            &build_divrem_func(15, U64, false, None, true, None),
            &interns,
            Profile::ReleaseSpeed,
        );
        let js_clobber = lower_fn(
            "u_clobber",
            &build_divrem_func(16, U64, false, None, false, Some(clobber_sym)),
            &interns,
            Profile::ReleaseSpeed,
        );

        assert_eq!(js_u_dr.matches(HELPER_UDIVREM).count(), 1, "{js_u_dr}");
        assert!(
            !js_u_dr.contains(&format!("{HELPER_UDIV}("))
                && !js_u_dr.contains(&format!("{HELPER_UREM}(")),
            "{js_u_dr}"
        );
        assert_eq!(js_u_rd.matches(HELPER_UDIVREM).count(), 1, "{js_u_rd}");
        assert!(
            !js_u_rd.contains(&format!("{HELPER_UDIV}("))
                && !js_u_rd.contains(&format!("{HELPER_UREM}(")),
            "{js_u_rd}"
        );
        assert_eq!(js_s_rd.matches(HELPER_SDIVREM).count(), 1, "{js_s_rd}");
        assert!(
            !js_s_rd.contains(&format!("{HELPER_SDIV}("))
                && !js_s_rd.contains(&format!("{HELPER_SREM}(")),
            "{js_s_rd}"
        );
        assert!(
            !js_10k_speed.contains("$__mires_i64_"),
            "ReleaseSpeed const 10000 div+rem should inline fused:\n{js_10k_speed}"
        );
        assert_eq!(
            js_10k_size.matches(HELPER_UDIVREM).count(),
            1,
            "{js_10k_size}"
        );
        assert_eq!(js_diff.matches(HELPER_UDIVREM).count(), 0, "{js_diff}");
        assert!(
            js_diff.contains(&format!("{HELPER_UDIV}("))
                && js_diff.contains(&format!("{HELPER_UREM}(")),
            "{js_diff}"
        );
        assert_eq!(
            js_clobber.matches(HELPER_UDIVREM).count(),
            0,
            "{js_clobber}"
        );
        assert!(
            js_clobber.contains(&format!("{HELPER_UDIV}("))
                && js_clobber.contains(&format!("{HELPER_UREM}(")),
            "{js_clobber}"
        );

        let preamble = helper_preamble(&[HELPER_UDIVREM, HELPER_SDIVREM, HELPER_UDIV, HELPER_UREM]);
        let script = format!(
            r#"const __rt = {{ js_abort(m) {{ throw new Error(m); }} }};
function may_clobber() {{}}
{preamble}
{js_u_dr}
{js_u_rd}
{js_s_rd}
{js_10k_speed}
{js_10k_size}
const uVals = [0n, 1n, 9999n, 10000n, 10001n, 0xffffffffn, 0x100000000n, 0xdeadbeefcafebaben, 0xffffffffffffffffn];
const uDivs = [1n, 2n, 7n, 10000n, 0x100000001n, 0xffffffffffffffffn];
for (const a of uVals) {{
  const exp10k = (a / 10000n) ^ (a % 10000n);
  if (u_10k_speed(a) !== exp10k) throw new Error("10k_speed " + a);
  if (u_10k_size(a) !== exp10k) throw new Error("10k_size " + a);
  for (const b of uDivs) {{
    const exp = (a / b) ^ (a % b);
    if (u_div_rem(a, b) !== exp) throw new Error("u_div_rem " + a + "," + b);
    if (u_rem_div(a, b) !== exp) throw new Error("u_rem_div " + a + "," + b);
  }}
}}
const sVals = [0n, 1n, -1n, 1000000000000n, -1000000000000n, 0x7fffffffffffffffn, -0x8000000000000000n];
const sDivs = [1n, -1n, 7n, -7n, 0x100000001n, -0x100000001n];
for (const a of sVals) {{
  for (const b of sDivs) {{
    if (a === -0x8000000000000000n && b === -1n) continue;
    const exp = BigInt.asIntN(64, (a / b) ^ (a % b));
    if (s_rem_div(a, b) !== exp) throw new Error("s_rem_div " + a + "," + b);
  }}
}}"#
        );
        run_node("same_block_div_rem_fusion", &script);
    }

    #[test]
    fn const_indexed_pair_array_scalarizes_to_int32_slots_with_zero_bigints() {
        let mut interns = test_interns();
        let init_sym = interns.intern_str("make_block16");

        // Function 1: `[u64; 16]` initialized by external `Call`, read & mutated via constant
        // indices inside a counted loop (`w[k] = w[k] + (w[(k+1)&15] ^ w[(k+14)&15])`).
        let mut b = FuncBuilder::new(item(20), sig(vec![USIZE], U64));
        let rounds = b.param(USIZE, NO_ORIGIN);
        let w = direct_call(
            &mut b,
            FuncBuilder::ENTRY,
            item(21),
            init_sym,
            Vec::new(),
            ARR_U64_16,
        );
        let zero_u = usize_const(&mut b, FuncBuilder::ENTRY, 0);
        let bb_loop = b.block();
        let iter = b.block_param(bb_loop, USIZE, NO_ORIGIN);
        let bb_body = b.block();
        let bb_exit = b.block();
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(bb_loop, vec![zero_u])),
        );
        let cond = b.op(
            bb_loop,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: iter,
                r: rounds,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            bb_loop,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, bb_body)],
                default: BlockTarget::bare(bb_exit),
            },
        );
        for k in 0..4u64 {
            let p_k = b.op(
                bb_body,
                OpKind::BorrowView {
                    root: Root::Value(w),
                    path: vec![Proj::ConstantIndex {
                        offset: k,
                        min_length: 16,
                        from_end: false,
                    }],
                    mutable: true,
                },
                MUT_U64,
                NO_ORIGIN,
            );
            let p_n = b.op(
                bb_body,
                OpKind::BorrowView {
                    root: Root::Value(w),
                    path: vec![Proj::ConstantIndex {
                        offset: (k + 1) & 15,
                        min_length: 16,
                        from_end: false,
                    }],
                    mutable: false,
                },
                REF_U64,
                NO_ORIGIN,
            );
            let v_k = b.op(bb_body, OpKind::Deref(p_k), U64, NO_ORIGIN);
            let v_n = b.op(bb_body, OpKind::Deref(p_n), U64, NO_ORIGIN);
            let upd = b.op(
                bb_body,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l: v_k,
                    r: v_n,
                    ty: U64,
                },
                U64,
                NO_ORIGIN,
            );
            b.effect(
                bb_body,
                OpKind::StoreThrough { ptr: p_k, v: upd },
                NO_ORIGIN,
            );
        }
        let one_u = usize_const(&mut b, bb_body, 1);
        let next = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: iter,
                r: one_u,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(bb_body, RTerm::Goto(BlockTarget::new(bb_loop, vec![next])));
        let p_out = b.op(
            bb_exit,
            OpKind::BorrowView {
                root: Root::Value(w),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 16,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let out_v = b.op(bb_exit, OpKind::Deref(p_out), U64, NO_ORIGIN);
        b.terminate(bb_exit, RTerm::Return(Some(out_v)));
        let js_call_init = lower_fn(
            "const_from_call",
            &b.finish(),
            &interns,
            Profile::ReleaseSpeed,
        );

        let loop_pos = js_call_init
            .find("for (;;)")
            .or_else(|| js_call_init.find("while"))
            .expect("loop must exist");
        let ret_pos = js_call_init.rfind("return").expect("return must exist");
        let loop_slice = &js_call_init[loop_pos..ret_pos];
        assert!(
            !loop_slice.contains("asIntN") && !loop_slice.contains("BigInt"),
            "scalarized constant-indexed loop body must contain ZERO BigInts:\n{js_call_init}"
        );

        // Function 2: `[u64; 4]` initialized from `Repeat` + overwritten via whole-array
        // `BorrowView` + `Aggregate` (`*s = [s[1] + k, s[2], s[3], s[0]]`) — ZERO BigInts until return!
        let mut b2 = FuncBuilder::new(item(22), sig(vec![], U64));
        let z64 = u64_const(&mut b2, FuncBuilder::ENTRY, 0x1000_0000_0000_0005);
        let arr = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Repeat { v: z64, count: 4 },
            ARR_U64_4,
            NO_ORIGIN,
        );
        let whole = b2.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(arr),
                path: Vec::new(),
                mutable: true,
            },
            MUT_ARR4,
            NO_ORIGIN,
        );
        let mut vals = Vec::new();
        for k in 0..4u64 {
            let ep = b2.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(whole),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: k,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: false,
                },
                REF_U64,
                NO_ORIGIN,
            );
            vals.push(b2.op(FuncBuilder::ENTRY, OpKind::Deref(ep), U64, NO_ORIGIN));
        }
        let delta = u64_const(&mut b2, FuncBuilder::ENTRY, 0x0000_0000_ffff_ffff);
        let n0 = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: vals[1],
                r: delta,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let agg = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: ARR_U64_4,
                variant: 0,
                active_field: None,
                fields: vec![n0, vals[2], vals[3], vals[0]],
            },
            ARR_U64_4,
            NO_ORIGIN,
        );
        b2.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: whole, v: agg },
            NO_ORIGIN,
        );
        let ep0 = b2.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(whole),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let r0 = b2.op(FuncBuilder::ENTRY, OpKind::Deref(ep0), U64, NO_ORIGIN);
        b2.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r0)));
        let js_rot = lower_fn(
            "const_rotate_agg",
            &b2.finish(),
            &interns,
            Profile::ReleaseSpeed,
        );
        assert!(
            !js_rot.contains("asIntN") && !js_rot.contains("Int32Array"),
            "Repeat+Aggregate constant-indexed array must use pure scalar slots:\n{js_rot}"
        );

        let script = format!(
            r#"function make_block16() {{
  return Array.from({{ length: 16 }}, (_, i) => (BigInt(i + 1) << 33n) | BigInt(i * 17 + 3));
}}
{js_call_init}
{js_rot}
const blk = make_block16();
for (let r = 0; r < 5; r++) {{
  for (let k = 0; k < 4; k++) blk[k] = BigInt.asUintN(64, blk[k] + blk[(k + 1) & 15]);
}}
if (const_from_call(5) !== blk[0]) throw new Error("const_from_call mismatch");
if (const_rotate_agg() !== 0x1000000100000004n) throw new Error("const_rotate_agg mismatch");"#
        );
        run_node("const_indexed_pair_array", &script);
    }

    #[test]
    fn dynamic_indexed_pair_array_lowers_to_int32array_pairs_with_zero_bigints_in_loop() {
        let mut interns = test_interns();
        let init_sym = interns.intern_str("make_block16");

        let mut b = FuncBuilder::new(item(30), sig(vec![USIZE], U64));
        let count = b.param(USIZE, NO_ORIGIN);
        let w = direct_call(
            &mut b,
            FuncBuilder::ENTRY,
            item(31),
            init_sym,
            Vec::new(),
            ARR_U64_16,
        );
        let zero_u = usize_const(&mut b, FuncBuilder::ENTRY, 0);
        let bb_loop = b.block();
        let i = b.block_param(bb_loop, USIZE, NO_ORIGIN);
        let bb_body = b.block();
        let bb_exit = b.block();
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(bb_loop, vec![zero_u])),
        );
        let cond = b.op(
            bb_loop,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: count,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            bb_loop,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, bb_body)],
                default: BlockTarget::bare(bb_exit),
            },
        );
        let mask15 = usize_const(&mut b, bb_body, 15);
        let one_u = usize_const(&mut b, bb_body, 1);
        let idx = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: i,
                r: mask15,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let i_plus_1 = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one_u,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let idx2 = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: i_plus_1,
                r: mask15,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        // Named dynamic pointer used for both read and write (`let p = &mut w[idx]; *p = *p + w[idx2]`)
        let p_dst = b.op(
            bb_body,
            OpKind::BorrowView {
                root: Root::Value(w),
                path: vec![Proj::Index(idx)],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        let p_src = b.op(
            bb_body,
            OpKind::BorrowView {
                root: Root::Value(w),
                path: vec![Proj::Index(idx2)],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let lhs = b.op(bb_body, OpKind::Deref(p_dst), U64, NO_ORIGIN);
        let rhs = b.op(bb_body, OpKind::Deref(p_src), U64, NO_ORIGIN);
        let sum = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: lhs,
                r: rhs,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b.effect(
            bb_body,
            OpKind::StoreThrough { ptr: p_dst, v: sum },
            NO_ORIGIN,
        );
        b.terminate(
            bb_body,
            RTerm::Goto(BlockTarget::new(bb_loop, vec![i_plus_1])),
        );
        let p_last = b.op(
            bb_exit,
            OpKind::BorrowView {
                root: Root::Value(w),
                path: vec![Proj::ConstantIndex {
                    offset: 15,
                    min_length: 16,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let out_v = b.op(bb_exit, OpKind::Deref(p_last), U64, NO_ORIGIN);
        b.terminate(bb_exit, RTerm::Return(Some(out_v)));
        let js_dyn = lower_fn("dyn_pair_arr", &b.finish(), &interns, Profile::ReleaseSpeed);

        assert!(
            js_dyn.contains("new Int32Array(16)"),
            "dynamic-indexed [u64; 16] must lower to paired Int32Array(16):\n{js_dyn}"
        );
        let user_loop_start = js_dyn.find("for (;;)").expect("user loop must exist");
        let ret_pos = js_dyn.rfind("return").expect("return must exist");
        let user_loop = &js_dyn[user_loop_start..ret_pos];
        assert!(
            !user_loop.contains("asIntN") && !user_loop.contains("BigInt"),
            "dynamic-indexed loop body must contain ZERO BigInts:\n{js_dyn}"
        );

        let script = format!(
            r#"function make_block16() {{
  return Array.from({{ length: 16 }}, (_, i) => (BigInt(i + 1) << 33n) | BigInt(0x80000001 + i));
}}
{js_dyn}
const blk = make_block16();
for (let i = 0; i < 64; i++) {{
  blk[i & 15] = BigInt.asUintN(64, blk[i & 15] + blk[(i + 1) & 15]);
}}
if (dyn_pair_arr(64) !== blk[15]) throw new Error("dyn_pair_arr mismatch");"#
        );
        run_node("dynamic_indexed_pair_array", &script);
    }

    #[test]
    fn escaping_pair_array_falls_back_cleanly_without_scalarizing() {
        let mut interns = test_interns();
        let esc_sym = interns.intern_str("escape_arr");

        // Case 1: `&mut w` escapes to an external call.
        let mut b = FuncBuilder::new(item(40), sig(vec![], U64));
        let z = u64_const(&mut b, FuncBuilder::ENTRY, 7);
        let w = b.op(
            FuncBuilder::ENTRY,
            OpKind::Repeat { v: z, count: 16 },
            ARR_U64_16,
            NO_ORIGIN,
        );
        let w_ref = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(w),
                path: Vec::new(),
                mutable: true,
            },
            MUT_ARR16,
            NO_ORIGIN,
        );
        let _ = direct_call(
            &mut b,
            FuncBuilder::ENTRY,
            item(41),
            esc_sym,
            vec![w_ref],
            UNIT,
        );
        let p0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(w),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 16,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let out = b.op(FuncBuilder::ENTRY, OpKind::Deref(p0), U64, NO_ORIGIN);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        let js_esc = lower_fn("escaping_arr", &b.finish(), &interns, Profile::ReleaseSpeed);
        assert!(
            !js_esc.contains("Int32Array") && !js_esc.contains("$0$lo"),
            "escaping array must fall back without scalarizing:\n{js_esc}"
        );

        // Case 2: array returned directly.
        let mut b2 = FuncBuilder::new(item(42), sig(vec![], ARR_U64_16));
        let z2 = u64_const(&mut b2, FuncBuilder::ENTRY, 9);
        let w2 = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Repeat { v: z2, count: 16 },
            ARR_U64_16,
            NO_ORIGIN,
        );
        let p0 = b2.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(w2),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 16,
                    from_end: false,
                }],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        let v1 = u64_const(&mut b2, FuncBuilder::ENTRY, 42);
        b2.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: p0, v: v1 },
            NO_ORIGIN,
        );
        b2.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(w2)));
        let js_ret = lower_fn(
            "returned_arr",
            &b2.finish(),
            &interns,
            Profile::ReleaseSpeed,
        );
        assert!(
            !js_ret.contains("Int32Array") && !js_ret.contains("$0$lo"),
            "returned array must fall back without scalarizing:\n{js_ret}"
        );
    }

    #[test]
    fn cell_backed_pair_array_const_and_dynamic_lower_without_bigints() {
        let interns = test_interns();

        // Case 1: unboxed `Cell([u64; 4])` initialized by `CellStore(ConstTree::Aggregate)` with
        // constant indexing -> pure scalar `(lo, hi)` locals, ZERO `BigInt`s before return!
        let mut b = FuncBuilder::new(item(50), sig(vec![], U64));
        let cell = b.cell(ARR_U64_4, false, NO_ORIGIN);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), NO_ORIGIN);
        let init_const = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 0x0000_0001_0000_0002,
                    width: mires_object::jir::types::IntWidth::W64,
                },
                ConstTree::Scalar {
                    bits: 0x0000_0003_0000_0004,
                    width: mires_object::jir::types::IntWidth::W64,
                },
                ConstTree::Scalar {
                    bits: 0x0000_0005_0000_0006,
                    width: mires_object::jir::types::IntWidth::W64,
                },
                ConstTree::Scalar {
                    bits: 0x0000_0007_0000_0008,
                    width: mires_object::jir::types::IntWidth::W64,
                },
            ])),
            ARR_U64_4,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell,
                v: init_const,
            },
            NO_ORIGIN,
        );
        let p0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 4,
                    from_end: false,
                }],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        let p3 = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![Proj::ConstantIndex {
                    offset: 3,
                    min_length: 4,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let v0 = b.op(FuncBuilder::ENTRY, OpKind::Deref(p0), U64, NO_ORIGIN);
        let v3 = b.op(FuncBuilder::ENTRY, OpKind::Deref(p3), U64, NO_ORIGIN);
        let sum = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v0,
                r: v3,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: p0, v: sum },
            NO_ORIGIN,
        );
        let out = b.op(FuncBuilder::ENTRY, OpKind::Deref(p0), U64, NO_ORIGIN);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        let js_cell_const = lower_fn(
            "cell_const_arr",
            &b.finish(),
            &interns,
            Profile::ReleaseSpeed,
        );
        assert!(
            !js_cell_const.contains("asIntN") && !js_cell_const.contains("Int32Array"),
            "const-initialized Cell([u64; 4]) must scalarize with zero BigInt unpack:\n{js_cell_const}"
        );

        // Case 2: unboxed `Cell([u64; 16])` initialized element-by-element (no CellStore) with
        // dynamic index read/write -> paired `Int32Array(16)` initialized at CellAlloc!
        let mut b2 = FuncBuilder::new(item(51), sig(vec![USIZE, U64], U64));
        let idx = b2.param(USIZE, NO_ORIGIN);
        let val = b2.param(U64, NO_ORIGIN);
        let cell2 = b2.cell(ARR_U64_16, false, NO_ORIGIN);
        b2.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell2), NO_ORIGIN);
        let mask15 = usize_const(&mut b2, FuncBuilder::ENTRY, 15);
        let slot = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: idx,
                r: mask15,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        let ep = b2.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell2),
                path: vec![Proj::Index(slot)],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        b2.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: ep, v: val },
            NO_ORIGIN,
        );
        let read_back = b2.op(FuncBuilder::ENTRY, OpKind::Deref(ep), U64, NO_ORIGIN);
        let one64 = u64_const(&mut b2, FuncBuilder::ENTRY, 1);
        let plus1 = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: read_back,
                r: one64,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b2.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(plus1)));
        let js_cell_dyn = lower_fn(
            "cell_dyn_arr",
            &b2.finish(),
            &interns,
            Profile::ReleaseSpeed,
        );
        assert!(
            js_cell_dyn.contains("new Int32Array(16)"),
            "dynamic Cell([u64; 16]) without CellStore must allocate Int32Array(16):\n{js_cell_dyn}"
        );

        let script = format!(
            r#"{js_cell_const}
{js_cell_dyn}
if (cell_const_arr() !== 0x000000080000000an) throw new Error("cell_const_arr mismatch");
if (cell_dyn_arr(21, 0xabcdef01ffffffffn) !== 0xabcdef0200000000n) throw new Error("cell_dyn_arr mismatch");"#
        );
        run_node("cell_backed_pair_array", &script);
    }

    struct NullNicheTestTypes {
        interns: Interns,
        u8_ty: TypeId,
        nz_u64: TypeId,
        opt_nz_u64: TypeId,
        nz_i64: TypeId,
        opt_nz_i64: TypeId,
        opt_nonmax_u64: TypeId,
        opt_u64_direct: TypeId,
        opt_nz_u64_tagged: TypeId,
    }

    fn null_niche_test_types() -> NullNicheTestTypes {
        use mires_object::jir::types::{
            EnumTagLayout, IntWidth, Niche, SpecializedEnumRepr, TransparentField,
            VariantDescriptor, WireEnumRepr,
        };

        let mut interns = test_interns();
        let u8_ty = TypeId(20);
        let pat_u64 = TypeId(21);
        let nz_u64 = TypeId(22);
        let opt_nz_u64 = TypeId(23);
        let pat_i64 = TypeId(24);
        let nz_i64 = TypeId(25);
        let opt_nz_i64 = TypeId(26);
        let pat_nonmax_u64 = TypeId(27);
        let nonmax_u64 = TypeId(28);
        let opt_nonmax_u64 = TypeId(29);
        let opt_u64_direct = TypeId(30);
        let opt_nz_u64_tagged = TypeId(31);

        let none_name = interns.intern_str("None");
        let some_name = interns.intern_str("Some");
        let nz_name = interns.intern_str("NonZero");
        let nm_name = interns.intern_str("NonMax");
        let f0_name = interns.intern_str("_0");

        interns.intern_type(int_desc(u8_ty, false, 8, IntRepr::Number));

        let add_nz_and_opt = |interns: &mut Interns,
                              pat_id: TypeId,
                              nz_id: TypeId,
                              opt_id: TypeId,
                              base_int: TypeId,
                              signed: bool,
                              struct_name: mires_object::jir::interns::StrId,
                              def_seed: u64,
                              niche_start: u128,
                              valid_range: (u128, u128),
                              specialize_null_niche: bool| {
            let mut pat = base_desc(pat_id, TypeKind::Pattern(base_int), 8);
            pat.js.peeled = base_int;
            pat.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
                signed,
                width: IntWidth::W64,
            });
            interns.intern_type(pat);

            let nz_field = FieldDescriptor {
                key: FieldKey::Transparent,
                ty: pat_id,
                offset: 0,
            };
            let mut nz = base_desc(
                nz_id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: def_seed,
                    },
                    args: vec![base_int],
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: struct_name,
                        fields: mires_object::index_vec::IndexVec::from(vec![nz_field]),
                        meta: mires_object::jir::types::StructMeta::default(),
                    },
                },
                8,
            );
            nz.js.transparent = Some(TransparentField {
                field: mires_object::jir::types::FieldIdx(0),
                ty: pat_id,
            });
            nz.js.peeled = base_int;
            nz.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
                signed,
                width: IntWidth::W64,
            });
            interns.intern_type(nz);

            let variants = vec![
                VariantDescriptor {
                    name: none_name,
                    fields: mires_object::index_vec::IndexVec::new(),
                    logical_discr: 0,
                },
                VariantDescriptor {
                    name: some_name,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(f0_name),
                        ty: nz_id,
                        offset: 0,
                    }]),
                    logical_discr: 1,
                },
            ];
            let mut opt = base_desc(
                opt_id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: def_seed + 1,
                    },
                    args: vec![nz_id],
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Enum {
                        variants: mires_object::index_vec::IndexVec::from(variants),
                        tag_layout: EnumTagLayout::Niche(Niche {
                            untagged_variant: mires_object::jir::types::VariantIdx(1),
                            niche_field: vec![
                                mires_object::jir::types::FieldIdx(0),
                                mires_object::jir::types::FieldIdx(0),
                            ],
                            niche_start,
                            valid_range,
                        }),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: mires_object::jir::types::EnumMeta::default(),
                    },
                },
                8,
            );
            opt.js.shape =
                mires_object::jir::types::JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            interns.intern_type(opt);
            if specialize_null_niche {
                interns.types.set_specialized_enum_repr(
                    opt_id,
                    SpecializedEnumRepr::NullNiche {
                        none_variant: mires_object::jir::types::VariantIdx(0),
                        some_variant: mires_object::jir::types::VariantIdx(1),
                    },
                );
            }
        };

        add_nz_and_opt(
            &mut interns,
            pat_u64,
            nz_u64,
            opt_nz_u64,
            U64,
            false,
            nz_name,
            900,
            0,
            (1, u128::from(u64::MAX)),
            true,
        );
        add_nz_and_opt(
            &mut interns,
            pat_i64,
            nz_i64,
            opt_nz_i64,
            I64,
            true,
            nz_name,
            910,
            0,
            (1, u128::from(u64::MAX)),
            true,
        );
        // Non-zero niche (`niche_start == u64::MAX`, e.g. `Option<NonMaxU64>`): MUST fail closed!
        add_nz_and_opt(
            &mut interns,
            pat_nonmax_u64,
            nonmax_u64,
            opt_nonmax_u64,
            U64,
            false,
            nm_name,
            920,
            u128::from(u64::MAX),
            (0, u128::from(u64::MAX - 1)),
            true,
        );
        // Unspecialized `WireEnumRepr::Tag` `Option<NonZeroU64>`: MUST fail closed!
        add_nz_and_opt(
            &mut interns,
            TypeId(32),
            TypeId(33),
            opt_nz_u64_tagged,
            U64,
            false,
            nz_name,
            930,
            0,
            (1, u128::from(u64::MAX)),
            false,
        );
        // Direct-tagged `Option<u64>` (size 16, `Some(0)` is valid): MUST fail closed!
        let mut opt_direct = base_desc(
            opt_u64_direct,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 940,
                },
                args: vec![U64],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Enum {
                    variants: mires_object::index_vec::IndexVec::from(vec![
                        VariantDescriptor {
                            name: none_name,
                            fields: mires_object::index_vec::IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: some_name,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(f0_name),
                                    ty: U64,
                                    offset: 8,
                                },
                            ]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: mires_object::jir::types::EnumMeta::default(),
                },
            },
            16,
        );
        opt_direct.js.shape =
            mires_object::jir::types::JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(opt_direct);
        interns.types.set_specialized_enum_repr(
            opt_u64_direct,
            SpecializedEnumRepr::NullNiche {
                none_variant: mires_object::jir::types::VariantIdx(0),
                some_variant: mires_object::jir::types::VariantIdx(1),
            },
        );

        NullNicheTestTypes {
            interns,
            u8_ty,
            nz_u64,
            opt_nz_u64,
            nz_i64,
            opt_nz_i64,
            opt_nonmax_u64,
            opt_u64_direct,
            opt_nz_u64_tagged,
        }
    }

    #[test]
    fn null_niche_i64_local_pair_lowering_avoids_bigints_across_switch_phi_and_unwrap() {
        let t = null_niche_test_types();

        // 1. Metadata soundness checks.
        let u64_info = null_niche_i64_info(&t.interns.types, t.opt_nz_u64)
            .expect("Option<NonZeroU64> must qualify");
        assert!(!u64_info.signed);
        assert_eq!(u64_info.none_variant, 0);
        assert_eq!(u64_info.some_variant, 1);
        assert_eq!(u64_info.some_field, 0);

        let i64_info = null_niche_i64_info(&t.interns.types, t.opt_nz_i64)
            .expect("Option<NonZeroI64> must qualify");
        assert!(i64_info.signed);

        assert!(
            null_niche_i64_info(&t.interns.types, t.opt_nonmax_u64).is_none(),
            "non-zero niche (Option<NonMaxU64>) must fail closed"
        );
        assert!(
            null_niche_i64_info(&t.interns.types, t.opt_u64_direct).is_none(),
            "direct-tagged Option<u64> must fail closed"
        );
        assert!(
            null_niche_i64_info(&t.interns.types, t.opt_nz_u64_tagged).is_none(),
            "non-NullNiche Option<NonZeroU64> must fail closed"
        );

        // 2. Non-escaping `Option<NonZeroU64>`: `NonZeroU64::new(x)` (`Transmute`) -> `Discriminant`
        //    + `Switch` -> `Field` unwrap -> `val.wrapping_add(1)` else `99` — ZERO BigInt ops
        //    inside the `Option<NonZeroU64>` construct/branch/unwrap pipeline!
        let mut b1 = FuncBuilder::new(item(60), sig(vec![U64], U64));
        let x1 = b1.param(U64, NO_ORIGIN);
        let opt1 = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: x1,
                from: U64,
                to: t.opt_nz_u64,
            },
            t.opt_nz_u64,
            NO_ORIGIN,
        );
        let d1 = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Discriminant(opt1),
            t.u8_ty,
            NO_ORIGIN,
        );
        let bb_none1 = b1.block();
        let bb_some1 = b1.block();
        b1.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: d1,
                scrut_ty: t.u8_ty,
                cases: vec![SwitchCase::bare(0, bb_none1)],
                default: BlockTarget::new(bb_some1, vec![]),
            },
        );
        let c99 = u64_const(&mut b1, bb_none1, 99);
        b1.terminate(bb_none1, RTerm::Return(Some(c99)));
        let nz1 = b1.op(
            bb_some1,
            OpKind::Field {
                base: opt1,
                variant: Some(1),
                field: 0,
            },
            t.nz_u64,
            NO_ORIGIN,
        );
        let raw1 = b1.op(
            bb_some1,
            OpKind::Field {
                base: nz1,
                variant: None,
                field: 0,
            },
            U64,
            NO_ORIGIN,
        );
        let one1 = u64_const(&mut b1, bb_some1, 1);
        let add1 = b1.op(
            bb_some1,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: raw1,
                r: one1,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b1.terminate(bb_some1, RTerm::Return(Some(add1)));
        let js_u64_local = lower_fn(
            "nz_u64_local",
            &b1.finish(),
            &t.interns,
            Profile::ReleaseSpeed,
        );
        assert!(
            !js_u64_local.contains("null") && !js_u64_local.contains("=>"),
            "local Option<NonZeroU64> must avoid null/IIFE packing:\n{js_u64_local}"
        );
        let if_pos = js_u64_local.find("if (").expect("branch on lo | hi");
        let ret_pos = js_u64_local.rfind("return").expect("some return");
        assert!(
            !js_u64_local[if_pos..ret_pos].contains("BigInt"),
            "branch and Field unwrap of Option<NonZeroU64> must use ZERO BigInt ops:\n{js_u64_local}"
        );

        // 3. `Option<NonZeroI64>` with `Aggregate(None)`, `Const(Some(i64::MIN))`, `Phi`,
        //    `Switch`, `Field`, and roundtrip `Transmute` back to `i64`.
        let mut b2 = FuncBuilder::new(item(61), sig(vec![USIZE, I64], I64));
        let mode = b2.param(USIZE, NO_ORIGIN);
        let x2 = b2.param(I64, NO_ORIGIN);
        let bb_m0 = b2.block();
        let bb_m1 = b2.block();
        let bb_m2 = b2.block();
        let bb_join = b2.block();
        let phi_opt = b2.block_param(bb_join, t.opt_nz_i64, NO_ORIGIN);
        b2.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: mode,
                scrut_ty: USIZE,
                cases: vec![SwitchCase::bare(0, bb_m0), SwitchCase::bare(1, bb_m1)],
                default: BlockTarget::new(bb_m2, vec![]),
            },
        );
        let opt_t = b2.op(
            bb_m0,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: x2,
                from: I64,
                to: t.opt_nz_i64,
            },
            t.opt_nz_i64,
            NO_ORIGIN,
        );
        b2.terminate(bb_m0, RTerm::Goto(BlockTarget::new(bb_join, vec![opt_t])));
        let opt_none = b2.op(
            bb_m1,
            OpKind::Aggregate {
                ty: t.opt_nz_i64,
                variant: 0,
                active_field: None,
                fields: vec![],
            },
            t.opt_nz_i64,
            NO_ORIGIN,
        );
        b2.terminate(
            bb_m1,
            RTerm::Goto(BlockTarget::new(bb_join, vec![opt_none])),
        );
        let opt_cmin = b2.op(
            bb_m2,
            OpKind::Const(ConstTree::Variant {
                variant: mires_object::jir::types::VariantIdx(1),
                fields: vec![ConstTree::Scalar {
                    bits: i64::MIN as u64 as u128,
                    width: mires_object::jir::types::IntWidth::W64,
                }],
            }),
            t.opt_nz_i64,
            NO_ORIGIN,
        );
        b2.terminate(
            bb_m2,
            RTerm::Goto(BlockTarget::new(bb_join, vec![opt_cmin])),
        );
        let d2 = b2.op(bb_join, OpKind::Discriminant(phi_opt), t.u8_ty, NO_ORIGIN);
        let bb_j_none = b2.block();
        let bb_j_some = b2.block();
        b2.terminate(
            bb_join,
            RTerm::Switch {
                scrut: d2,
                scrut_ty: t.u8_ty,
                cases: vec![SwitchCase::bare(0, bb_j_none)],
                default: BlockTarget::new(bb_j_some, vec![]),
            },
        );
        let rt_zero = b2.op(
            bb_j_none,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: phi_opt,
                from: t.opt_nz_i64,
                to: I64,
            },
            I64,
            NO_ORIGIN,
        );
        b2.terminate(bb_j_none, RTerm::Return(Some(rt_zero)));
        let nz2 = b2.op(
            bb_j_some,
            OpKind::Field {
                base: phi_opt,
                variant: Some(1),
                field: 0,
            },
            t.nz_i64,
            NO_ORIGIN,
        );
        let raw2 = b2.op(
            bb_j_some,
            OpKind::Field {
                base: nz2,
                variant: None,
                field: 0,
            },
            I64,
            NO_ORIGIN,
        );
        b2.terminate(bb_j_some, RTerm::Return(Some(raw2)));
        let js_i64_phi = lower_fn(
            "nz_i64_phi",
            &b2.finish(),
            &t.interns,
            Profile::ReleaseSpeed,
        );
        assert!(
            !js_i64_phi.contains("null") && !js_i64_phi.contains("=>"),
            "Phi/Aggregate/Const/Transmute Option<NonZeroI64> must avoid null/IIFE:\n{js_i64_phi}"
        );

        let script = format!(
            r#"{js_u64_local}
{js_i64_phi}
function eq(name, got, want) {{
  if (got !== want) throw new Error(name + ": got " + String(got) + ", want " + String(want));
}}
const U64_MAX = 0xffffffffffffffffn;
const I64_MIN = -0x8000000000000000n;
const BIT32 = 1n << 32n;

eq("u64_local(0)", nz_u64_local(0n), 99n);
eq("u64_local(1)", nz_u64_local(1n), 2n);
eq("u64_local(U64_MAX)", nz_u64_local(U64_MAX), 0n);
eq("u64_local(1<<32)", nz_u64_local(BIT32), BIT32 + 1n);

eq("i64_phi(0, 0)", nz_i64_phi(0, 0n), 0n);
eq("i64_phi(0, 1)", nz_i64_phi(0, 1n), 1n);
eq("i64_phi(0, -1)", nz_i64_phi(0, -1n), -1n);
eq("i64_phi(0, I64_MIN)", nz_i64_phi(0, I64_MIN), I64_MIN);
eq("i64_phi(0, 1<<32)", nz_i64_phi(0, BIT32), BIT32);
eq("i64_phi(1, 7)", nz_i64_phi(1, 7n), 0n);
eq("i64_phi(2, 0)", nz_i64_phi(2, 0n), I64_MIN);"#
        );
        run_node("null_niche_i64_local_pair_lowering", &script);
    }

    #[test]
    fn null_niche_i64_escaping_signedness_and_nonzero_niche_fail_closed() {
        let t = null_niche_test_types();

        // 1. Escaping materialization (both `u64` and `i64`): construct `opt`, inspect discriminant
        //    locally, AND return `opt` as canonical `BigInt | null`!
        let build_escaping = |id: u64, int_ty: TypeId, opt_ty: TypeId| {
            let mut b = FuncBuilder::new(item(id), sig(vec![int_ty], opt_ty));
            let x = b.param(int_ty, NO_ORIGIN);
            let opt = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: x,
                    from: int_ty,
                    to: opt_ty,
                },
                opt_ty,
                NO_ORIGIN,
            );
            let d = b.op(
                FuncBuilder::ENTRY,
                OpKind::Discriminant(opt),
                t.u8_ty,
                NO_ORIGIN,
            );
            let bb_n = b.block();
            let bb_s = b.block();
            b.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: d,
                    scrut_ty: t.u8_ty,
                    cases: vec![SwitchCase::bare(0, bb_n)],
                    default: BlockTarget::new(bb_s, vec![]),
                },
            );
            let none_c = b.op(
                bb_n,
                OpKind::Aggregate {
                    ty: opt_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![],
                },
                opt_ty,
                NO_ORIGIN,
            );
            b.terminate(bb_n, RTerm::Return(Some(none_c)));
            b.terminate(bb_s, RTerm::Return(Some(opt)));
            b.finish()
        };
        let js_esc_u64 = lower_fn(
            "esc_nz_u64",
            &build_escaping(62, U64, t.opt_nz_u64),
            &t.interns,
            Profile::ReleaseSpeed,
        );
        let js_esc_i64 = lower_fn(
            "esc_nz_i64",
            &build_escaping(63, I64, t.opt_nz_i64),
            &t.interns,
            Profile::ReleaseSpeed,
        );

        // 2. Direct immediate-escape `Transmute(i64 -> Option<NonZeroI64>)` and reverse
        //    `Transmute(Option<NonZeroI64> param -> i64)`.
        let mut b5a = FuncBuilder::new(item(64), sig(vec![I64], t.opt_nz_i64));
        let p5a = b5a.param(I64, NO_ORIGIN);
        let r5a = b5a.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p5a,
                from: I64,
                to: t.opt_nz_i64,
            },
            t.opt_nz_i64,
            NO_ORIGIN,
        );
        b5a.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r5a)));
        let js_direct_to_opt = lower_fn(
            "direct_i64_to_opt",
            &b5a.finish(),
            &t.interns,
            Profile::ReleaseSpeed,
        );

        let mut b5b = FuncBuilder::new(item(65), sig(vec![t.opt_nz_i64], I64));
        let p5b = b5b.param(t.opt_nz_i64, NO_ORIGIN);
        let r5b = b5b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p5b,
                from: t.opt_nz_i64,
                to: I64,
            },
            I64,
            NO_ORIGIN,
        );
        b5b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r5b)));
        let js_direct_from_opt = lower_fn(
            "direct_opt_to_i64",
            &b5b.finish(),
            &t.interns,
            Profile::ReleaseSpeed,
        );

        // 3. Non-zero niche (`Option<NonMaxU64>`, niche at `u64::MAX`) MUST stay canonical and
        //    preserve exact `None` at `u64::MAX` and `Some(0)` at `0`.
        let mut b6 = FuncBuilder::new(item(66), sig(vec![U64], t.opt_nonmax_u64));
        let p6 = b6.param(U64, NO_ORIGIN);
        let r6 = b6.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p6,
                from: U64,
                to: t.opt_nonmax_u64,
            },
            t.opt_nonmax_u64,
            NO_ORIGIN,
        );
        b6.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r6)));
        let js_nonmax = lower_fn(
            "nonmax_u64_opt",
            &b6.finish(),
            &t.interns,
            Profile::ReleaseSpeed,
        );

        let script = format!(
            r#"{js_esc_u64}
{js_esc_i64}
{js_direct_to_opt}
{js_direct_from_opt}
{js_nonmax}
function eq(name, got, want) {{
  if (got !== want) throw new Error(name + ": got " + String(got) + ", want " + String(want));
}}
const U64_MAX = 0xffffffffffffffffn;
const I64_MIN = -0x8000000000000000n;
const I64_MAX = 0x7fffffffffffffffn;
const BIT32 = 1n << 32n;

eq("esc_u64(0)", esc_nz_u64(0n), null);
eq("esc_u64(1)", esc_nz_u64(1n), 1n);
eq("esc_u64(U64_MAX)", esc_nz_u64(U64_MAX), U64_MAX);
eq("esc_u64(1<<32)", esc_nz_u64(BIT32), BIT32);

eq("esc_i64(0)", esc_nz_i64(0n), null);
eq("esc_i64(1)", esc_nz_i64(1n), 1n);
eq("esc_i64(-1)", esc_nz_i64(-1n), -1n);
eq("esc_i64(I64_MIN)", esc_nz_i64(I64_MIN), I64_MIN);
eq("esc_i64(I64_MAX)", esc_nz_i64(I64_MAX), I64_MAX);
eq("esc_i64(1<<32)", esc_nz_i64(BIT32), BIT32);

eq("direct_to_opt(0)", direct_i64_to_opt(0n), null);
eq("direct_to_opt(I64_MIN)", direct_i64_to_opt(I64_MIN), I64_MIN);
eq("direct_to_opt(-1)", direct_i64_to_opt(-1n), -1n);
eq("direct_from_opt(null)", direct_opt_to_i64(null), 0n);
eq("direct_from_opt(I64_MIN)", direct_opt_to_i64(I64_MIN), I64_MIN);
eq("direct_from_opt(-1)", direct_opt_to_i64(-1n), -1n);
eq("direct_from_opt(1<<32)", direct_opt_to_i64(BIT32), BIT32);

eq("nonmax(U64_MAX)", nonmax_u64_opt(U64_MAX), null);
eq("nonmax(0)", nonmax_u64_opt(0n), 0n);
eq("nonmax(1<<32)", nonmax_u64_opt(BIT32), BIT32);"#
        );
        run_node("null_niche_i64_escaping_and_nonzero_niche", &script);
    }

    fn build_raw_pair_array_loop_fn(
        raw_mut_arr16: TypeId,
        raw_const_arr16: TypeId,
        raw_mut_u64: TypeId,
        raw_const_u64: TypeId,
    ) -> Func {
        let mut b = FuncBuilder::new(item(70), sig(vec![U64], U64));
        let seed = b.param(U64, NO_ORIGIN);
        let cell = b.cell(ARR_U64_16, false, NO_ORIGIN);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), NO_ORIGIN);
        let z64 = u64_const(&mut b, FuncBuilder::ENTRY, 0);
        let init_arr = b.op(
            FuncBuilder::ENTRY,
            OpKind::Repeat { v: z64, count: 16 },
            ARR_U64_16,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell, v: init_arr },
            NO_ORIGIN,
        );
        let zero_u = usize_const(&mut b, FuncBuilder::ENTRY, 0);
        let sixteen = usize_const(&mut b, FuncBuilder::ENTRY, 16);
        let one_u = usize_const(&mut b, FuncBuilder::ENTRY, 1);

        let bb_w = b.block();
        let wi = b.block_param(bb_w, USIZE, NO_ORIGIN);
        let bb_wbody = b.block();
        let bb_r = b.block();
        let ri = b.block_param(bb_r, USIZE, NO_ORIGIN);
        let racc = b.block_param(bb_r, U64, NO_ORIGIN);
        let bb_rbody = b.block();
        let bb_exit = b.block();

        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(bb_w, vec![zero_u])),
        );
        let wcond = b.op(
            bb_w,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: wi,
                r: sixteen,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            bb_w,
            RTerm::Switch {
                scrut: wcond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, bb_wbody)],
                default: BlockTarget::new(bb_r, vec![zero_u, z64]),
            },
        );
        let whole_mut = b.op(
            bb_wbody,
            OpKind::RawView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            raw_mut_arr16,
            NO_ORIGIN,
        );
        let elem_raw = b.op(
            bb_wbody,
            OpKind::RawView {
                root: Root::Value(whole_mut),
                path: vec![Proj::Deref, Proj::Index(wi)],
                mutable: true,
            },
            raw_mut_u64,
            NO_ORIGIN,
        );
        let elem_cast = b.op(
            bb_wbody,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: elem_raw,
                from: raw_mut_u64,
                to: raw_mut_u64,
            },
            raw_mut_u64,
            NO_ORIGIN,
        );
        let wi64 = b.op(
            bb_wbody,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: wi,
                from: USIZE,
                to: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let val = b.op(
            bb_wbody,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: seed,
                r: wi64,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b.effect(
            bb_wbody,
            OpKind::StoreThrough {
                ptr: elem_cast,
                v: val,
            },
            NO_ORIGIN,
        );
        let wnext = b.op(
            bb_wbody,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: wi,
                r: one_u,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(bb_wbody, RTerm::Goto(BlockTarget::new(bb_w, vec![wnext])));

        let rcond = b.op(
            bb_r,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: ri,
                r: sixteen,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            bb_r,
            RTerm::Switch {
                scrut: rcond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, bb_rbody)],
                default: BlockTarget::bare(bb_exit),
            },
        );
        let whole_mut_r = b.op(
            bb_rbody,
            OpKind::RawView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            raw_mut_arr16,
            NO_ORIGIN,
        );
        let whole_const_r = b.op(
            bb_rbody,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: whole_mut_r,
                from: raw_mut_arr16,
                to: raw_const_arr16,
            },
            raw_const_arr16,
            NO_ORIGIN,
        );
        let relem_raw = b.op(
            bb_rbody,
            OpKind::RawView {
                root: Root::Value(whole_const_r),
                path: vec![Proj::Deref, Proj::Index(ri)],
                mutable: false,
            },
            raw_const_u64,
            NO_ORIGIN,
        );
        let relem_cast = b.op(
            bb_rbody,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: relem_raw,
                from: raw_const_u64,
                to: raw_const_u64,
            },
            raw_const_u64,
            NO_ORIGIN,
        );
        let loaded = b.op(bb_rbody, OpKind::Deref(relem_cast), U64, NO_ORIGIN);
        let acc_next = b.op(
            bb_rbody,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: racc,
                r: loaded,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let rnext = b.op(
            bb_rbody,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: ri,
                r: one_u,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(
            bb_rbody,
            RTerm::Goto(BlockTarget::new(bb_r, vec![rnext, acc_next])),
        );
        b.terminate(bb_exit, RTerm::Return(Some(racc)));
        b.finish()
    }

    #[test]
    fn raw_view_and_pointer_preserving_cast_scalarize_pair_array_and_reject_slice_or_transmute() {
        let mut interns = test_interns();
        let raw_mut_arr16 = TypeId(70);
        let raw_const_arr16 = TypeId(71);
        let raw_mut_u64 = TypeId(72);
        let raw_const_u64 = TypeId(73);
        let slice_u64 = TypeId(74);
        let raw_mut_slice_u64 = TypeId(75);
        let raw_mut_i64 = TypeId(76);

        let raw_desc = |id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm| {
            let mut d = base_desc(id, TypeKind::RawPointer { pointee, mutable }, 4);
            d.js.shape = mires_object::jir::types::JsShape::Pointer(form);
            d
        };
        interns.intern_type(raw_desc(raw_mut_arr16, ARR_U64_16, true, PointerForm::Thin));
        interns.intern_type(raw_desc(
            raw_const_arr16,
            ARR_U64_16,
            false,
            PointerForm::Thin,
        ));
        interns.intern_type(raw_desc(raw_mut_u64, U64, true, PointerForm::Slot));
        interns.intern_type(raw_desc(raw_const_u64, U64, false, PointerForm::Slot));
        interns.intern_type(base_desc(slice_u64, TypeKind::Slice(U64), 0));
        interns.intern_type(raw_desc(
            raw_mut_slice_u64,
            slice_u64,
            true,
            PointerForm::FatSlice,
        ));
        interns.intern_type(raw_desc(raw_mut_i64, I64, true, PointerForm::Slot));

        let pos_fn = build_raw_pair_array_loop_fn(
            raw_mut_arr16,
            raw_const_arr16,
            raw_mut_u64,
            raw_const_u64,
        );
        let js_pos = lower_fn("raw_pair_arr", &pos_fn, &interns, Profile::ReleaseSpeed);
        assert!(
            js_pos.contains("new Int32Array(16)"),
            "RawView + pointer-preserving Cast must scalarize [u64; 16] into paired Int32Arrays:\n{js_pos}"
        );
        assert!(
            !js_pos.contains("0n, 0n"),
            "scalarized Repeat initializer must not allocate a BigInt[] literal:\n{js_pos}"
        );

        // 2. Negative A: PointerCoercion unsizing `*mut [u64; 16] -> *mut [u64]` (slice) fails closed.
        let mut b_slice = FuncBuilder::new(item(71), sig(vec![U64], USIZE));
        let sv = b_slice.param(U64, NO_ORIGIN);
        let s_arr = b_slice.op(
            FuncBuilder::ENTRY,
            OpKind::Repeat { v: sv, count: 16 },
            ARR_U64_16,
            NO_ORIGIN,
        );
        let s_whole = b_slice.op(
            FuncBuilder::ENTRY,
            OpKind::RawView {
                root: Root::Value(s_arr),
                path: Vec::new(),
                mutable: true,
            },
            raw_mut_arr16,
            NO_ORIGIN,
        );
        let s_unsized = b_slice.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: s_whole,
                from: raw_mut_arr16,
                to: raw_mut_slice_u64,
            },
            raw_mut_slice_u64,
            NO_ORIGIN,
        );
        let s_len = b_slice.op(
            FuncBuilder::ENTRY,
            OpKind::Unary {
                op: mires_object::jir::semantic::UnaryOp::PtrMetadata,
                v: s_unsized,
                ty: raw_mut_slice_u64,
            },
            USIZE,
            NO_ORIGIN,
        );
        b_slice.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s_len)));
        let js_slice = lower_fn(
            "unsized_slice_reject",
            &b_slice.finish(),
            &interns,
            Profile::ReleaseSpeed,
        );
        assert!(
            !js_slice.contains("Int32Array"),
            "unsizing PointerCoercion to slice must fail closed:\n{js_slice}"
        );

        // 3. Negative B: `CastKind::Transmute` on element pointer fails closed.
        let mut b_xm = FuncBuilder::new(item(72), sig(vec![U64], I64));
        let xv = b_xm.param(U64, NO_ORIGIN);
        let x_arr = b_xm.op(
            FuncBuilder::ENTRY,
            OpKind::Repeat { v: xv, count: 16 },
            ARR_U64_16,
            NO_ORIGIN,
        );
        let x_idx = usize_const(&mut b_xm, FuncBuilder::ENTRY, 3);
        let x_ep = b_xm.op(
            FuncBuilder::ENTRY,
            OpKind::RawView {
                root: Root::Value(x_arr),
                path: vec![Proj::Index(x_idx)],
                mutable: true,
            },
            raw_mut_u64,
            NO_ORIGIN,
        );
        let x_xm = b_xm.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: x_ep,
                from: raw_mut_u64,
                to: raw_mut_i64,
            },
            raw_mut_i64,
            NO_ORIGIN,
        );
        let x_val = b_xm.op(FuncBuilder::ENTRY, OpKind::Deref(x_xm), I64, NO_ORIGIN);
        b_xm.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x_val)));
        let js_xm = lower_fn(
            "transmute_elem_reject",
            &b_xm.finish(),
            &interns,
            Profile::ReleaseSpeed,
        );
        assert!(
            !js_xm.contains("Int32Array") && !js_xm.contains("$lo") && js_xm.contains("[$v0,"),
            "CastKind::Transmute on element pointer must fail closed:\n{js_xm}"
        );

        let script = format!(
            r#"{js_pos}
function refRaw(seed) {{
  let acc = 0n;
  for (let i = 0n; i < 16n; i++) acc ^= (seed + i) & 0xffffffffffffffffn;
  return acc;
}}
for (const s of [0n, 1n, 0xfffffff8n, 0xfffffffffffffff8n, 0x0123456789abcdefn]) {{
  const got = raw_pair_arr(s);
  const want = refRaw(s);
  if (got !== want) throw new Error("raw_pair_arr(" + s + "): got " + got + ", want " + want);
}}"#
        );
        run_node("raw_view_and_cast_pair_array", &script);
    }

    #[test]
    fn non_escaping_slice_unsizing_pointer_coercion_scalarizes_pair_array() {
        let mut interns = test_interns();
        let ref_mut_arr16 = TypeId(80);
        let slice_u64 = TypeId(81);
        let ref_mut_slice_u64 = TypeId(82);
        let ref_mut_u64 = TypeId(83);
        let ref_const_u64 = TypeId(84);

        let ref_desc = |id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm| {
            let mut d = base_desc(id, TypeKind::Reference { pointee, mutable }, 4);
            d.js.shape = mires_object::jir::types::JsShape::Pointer(form);
            d
        };
        interns.intern_type(ref_desc(ref_mut_arr16, ARR_U64_16, true, PointerForm::Thin));
        interns.intern_type(base_desc(slice_u64, TypeKind::Slice(U64), 0));
        interns.intern_type(ref_desc(
            ref_mut_slice_u64,
            slice_u64,
            true,
            PointerForm::FatSlice,
        ));
        interns.intern_type(ref_desc(ref_mut_u64, U64, true, PointerForm::Slot));
        interns.intern_type(ref_desc(ref_const_u64, U64, false, PointerForm::Slot));

        // Function: `let mut w = [seed; 16]; let s: &mut [u64] = &mut w; for i in 0..16 { s[i] ^= i as u64; } s[idx]`
        let mut b = FuncBuilder::new(item(80), sig(vec![U64, USIZE], U64));
        let seed = b.param(U64, NO_ORIGIN);
        let out_idx = b.param(USIZE, NO_ORIGIN);
        let cell = b.cell(ARR_U64_16, false, NO_ORIGIN);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), NO_ORIGIN);
        let init_arr = b.op(
            FuncBuilder::ENTRY,
            OpKind::Repeat { v: seed, count: 16 },
            ARR_U64_16,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell, v: init_arr },
            NO_ORIGIN,
        );
        let arr_ref = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            ref_mut_arr16,
            NO_ORIGIN,
        );
        let slice_ref = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: arr_ref,
                from: ref_mut_arr16,
                to: ref_mut_slice_u64,
            },
            ref_mut_slice_u64,
            NO_ORIGIN,
        );
        let zero = usize_const(&mut b, FuncBuilder::ENTRY, 0);
        let limit = usize_const(&mut b, FuncBuilder::ENTRY, 16);
        let one = usize_const(&mut b, FuncBuilder::ENTRY, 1);

        let bb_hdr = b.block();
        let bb_body = b.block();
        let bb_exit = b.block();
        let idx = b.block_param(bb_hdr, USIZE, NO_ORIGIN);
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(bb_hdr, vec![zero])),
        );
        let cond = b.op(
            bb_hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: idx,
                r: limit,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            bb_hdr,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, bb_body)],
                default: BlockTarget::bare(bb_exit),
            },
        );
        let ep_mut = b.op(
            bb_body,
            OpKind::BorrowView {
                root: Root::Value(slice_ref),
                path: vec![Proj::Deref, Proj::Index(idx)],
                mutable: true,
            },
            ref_mut_u64,
            NO_ORIGIN,
        );
        let cur = b.op(bb_body, OpKind::Deref(ep_mut), U64, NO_ORIGIN);
        let idx_u64 = b.op(
            bb_body,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: idx,
                from: USIZE,
                to: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let xored = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: cur,
                r: idx_u64,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b.effect(
            bb_body,
            OpKind::StoreThrough {
                ptr: ep_mut,
                v: xored,
            },
            NO_ORIGIN,
        );
        let next = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: idx,
                r: one,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(bb_body, RTerm::Goto(BlockTarget::new(bb_hdr, vec![next])));

        let ep_out = b.op(
            bb_exit,
            OpKind::BorrowView {
                root: Root::Value(slice_ref),
                path: vec![Proj::Deref, Proj::Index(out_idx)],
                mutable: false,
            },
            ref_const_u64,
            NO_ORIGIN,
        );
        let ret = b.op(bb_exit, OpKind::Deref(ep_out), U64, NO_ORIGIN);
        b.terminate(bb_exit, RTerm::Return(Some(ret)));

        let js = lower_fn(
            "slice_unsize_arr",
            &b.finish(),
            &interns,
            Profile::ReleaseSpeed,
        );
        assert!(
            js.contains("new Int32Array(16)"),
            "non-escaping `&mut [u64; 16] -> &mut [u64]` slice unsizing must scalarize into Int32Array(16):\n{js}"
        );
        assert!(
            !js.contains("$b:"),
            "unsized slice pointer must not materialize a fat-slice object:\n{js}"
        );

        let script = format!(
            r#"{js}
for (const seed of [0n, 0x123456789abcdef0n, 0xffffffffffffffffn]) {{
  for (let i = 0; i < 16; i++) {{
    const got = slice_unsize_arr(seed, i);
    const want = seed ^ BigInt(i);
    if (got !== want) throw new Error("mismatch at i=" + i + ": got " + got + ", want " + want);
  }}
}}"#
        );
        run_node("slice_unsize_pair_array", &script);
    }

    #[test]
    fn bigint_native_admits_u128_u64_casts_and_keeps_pure_u64_arith_as_pair() {
        let mut interns = test_interns();
        const U128: TypeId = TypeId(100);
        const I128: TypeId = TypeId(101);
        const U32: TypeId = TypeId(102);
        interns.intern_type(int_desc(U128, false, 128, IntRepr::BigInt));
        interns.intern_type(int_desc(I128, true, 128, IntRepr::BigInt));
        interns.intern_type(int_desc(U32, false, 32, IntRepr::Number));

        let analyze = |func: &Func| {
            let opts = Opts::default()
                .with_optimizer(OptimizerConfig::on())
                .with_profile(Some(Profile::ReleaseSpeed));
            let plan = fuse::plan_raw(func, None, &interns.types, &interns, &opts);
            let mut defs: IndexVec<ValueId, Option<(u32, u32)>> =
                IndexVec::from_elem(None, func.values.len());
            for (bi, block) in func.blocks.iter_enumerated() {
                for (oi, op) in block.all_ops().enumerate() {
                    if let Some(r) = op.result {
                        defs[r] = Some((bi.0, oi as u32));
                    }
                }
            }
            let carried = std::collections::BTreeMap::new();
            let empty_split = std::collections::BTreeSet::new();
            analyze_i64_function(&I64AnalysisInputs {
                func,
                plan: &plan,
                table: &interns.types,
                interns: &interns,
                defs: &defs,
                carried_pairs: &carried,
                abi: None,
                target_abi: None,
                i128_limb_values: None,
                split_i64_fields: &empty_split,
            })
        };

        // 1. Strength-reduction shape: `let y: u128 = (x as u128) * m; let z: u64 = (y >> 64) as u64;`
        //    Both `x` and `z` stay canonical BigInt (`bigint_native == true`).
        let mut b1 = FuncBuilder::new(item(300), sig(vec![U64, U128], U64));
        let x = b1.param(U64, NO_ORIGIN);
        let m = b1.param(U128, NO_ORIGIN);
        let x_wide = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: x,
                from: U64,
                to: U128,
            },
            U128,
            NO_ORIGIN,
        );
        let prod = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Mul,
                l: x_wide,
                r: m,
                ty: U128,
            },
            U128,
            NO_ORIGIN,
        );
        let sh64 = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 64,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        let hi = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Shr,
                l: prod,
                r: sh64,
                ty: U128,
            },
            U128,
            NO_ORIGIN,
        );
        let z = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: hi,
                from: U128,
                to: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b1.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(z)));
        let f1 = b1.finish();
        let a1 = analyze(&f1);
        assert!(
            a1.bigint_native.get(x).copied().unwrap_or(false),
            "u64 param feeding `as u128` must stay bigint_native"
        );
        assert!(
            a1.bigint_native.get(z).copied().unwrap_or(false),
            "u64 result of `u128 as u64` must stay bigint_native"
        );

        // 2. Signed i64 <-> i128 loop-carried cast chain also stays bigint_native across phis.
        let mut b2 = FuncBuilder::new(item(301), sig(vec![I64, I128, BOOL], I64));
        let init = b2.param(I64, NO_ORIGIN);
        let mult = b2.param(I128, NO_ORIGIN);
        let cond = b2.param(BOOL, NO_ORIGIN);
        let bb_hdr = b2.block();
        let bb_exit = b2.block();
        let acc = b2.block_param(bb_hdr, I64, NO_ORIGIN);
        b2.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(bb_hdr, vec![init])),
        );
        let acc_wide = b2.op(
            bb_hdr,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: acc,
                from: I64,
                to: I128,
            },
            I128,
            NO_ORIGIN,
        );
        let p2 = b2.op(
            bb_hdr,
            OpKind::Binary {
                op: BinaryOp::Mul,
                l: acc_wide,
                r: mult,
                ty: I128,
            },
            I128,
            NO_ORIGIN,
        );
        let next = b2.op(
            bb_hdr,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: p2,
                from: I128,
                to: I64,
            },
            I64,
            NO_ORIGIN,
        );
        b2.terminate(
            bb_hdr,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(1, BlockTarget::new(bb_hdr, vec![next]))],
                default: BlockTarget::bare(bb_exit),
            },
        );
        b2.terminate(bb_exit, RTerm::Return(Some(next)));
        let f2 = b2.finish();
        let a2 = analyze(&f2);
        assert!(a2.bigint_native.get(init).copied().unwrap_or(false));
        assert!(a2.bigint_native.get(acc).copied().unwrap_or(false));
        assert!(a2.bigint_native.get(next).copied().unwrap_or(false));

        // 3. Negative: pure u64 bitwise/add arithmetic (sha2-like) MUST remain i64_pair.
        let mut b3 = FuncBuilder::new(item(302), sig(vec![U64, U64], U64));
        let p_a = b3.param(U64, NO_ORIGIN);
        let p_b = b3.param(U64, NO_ORIGIN);
        let xored = b3.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: p_a,
                r: p_b,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let added = b3.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: xored,
                r: p_b,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b3.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(added)));
        let f3 = b3.finish();
        let a3 = analyze(&f3);
        assert!(!a3.bigint_native.get(p_a).copied().unwrap_or(false));
        assert!(!a3.bigint_native.get(p_b).copied().unwrap_or(false));
        assert!(!a3.bigint_native.get(xored).copied().unwrap_or(false));
        assert!(!a3.bigint_native.get(added).copied().unwrap_or(false));

        // 4. Negative: u64 used by BOTH `as u128` AND `u64` arithmetic stays i64_pair.
        let mut b4 = FuncBuilder::new(item(303), sig(vec![U64], U64));
        let u = b4.param(U64, NO_ORIGIN);
        let u_wide = b4.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: u,
                from: U64,
                to: U128,
            },
            U128,
            NO_ORIGIN,
        );
        let u_back = b4.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: u_wide,
                from: U128,
                to: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let mixed = b4.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: u,
                r: u_back,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b4.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(mixed)));
        let f4 = b4.finish();
        let a4 = analyze(&f4);
        assert!(!a4.bigint_native.get(u).copied().unwrap_or(false));
        assert!(!a4.bigint_native.get(u_back).copied().unwrap_or(false));
        assert!(!a4.bigint_native.get(mixed).copied().unwrap_or(false));
    }

    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end MIR fixture registers MaybeUninit/slice/raw-ptr types, loop IR, and Node oracle"
    )]
    #[test]
    fn pair_array_maybe_uninit_slice_offset_and_transmute_transfer() {
        use mires_object::jir::semantic::UnaryOp;
        use mires_object::jir::types::TransparentField;

        const MU_U64: TypeId = TypeId(40);
        const ARR_MU4: TypeId = TypeId(41);
        const MUT_ARR_MU4: TypeId = TypeId(42);
        const SLICE_MU: TypeId = TypeId(43);
        const MUT_SLICE_MU: TypeId = TypeId(44);
        const RAW_MUT_MU: TypeId = TypeId(45);

        let mut interns = test_interns();
        let mu_name = interns.intern_str("MaybeUninitU64");
        let f_uninit = interns.intern_str("uninit");
        let f_value = interns.intern_str("value");
        let mu_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(f_uninit),
                ty: UNIT,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(f_value),
                ty: U64,
                offset: 0,
            },
        ];
        let mut mu_desc = base_desc(
            MU_U64,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 4040,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Union {
                    name: mu_name,
                    fields: mires_object::index_vec::IndexVec::from(mu_fields),
                    opaque: false,
                },
            },
            8,
        );
        mu_desc.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
            signed: false,
            width: mires_object::jir::types::IntWidth::W64,
        });
        mu_desc.js.crosses_transparent_union = true;
        mu_desc.js.transparent = Some(TransparentField {
            field: mires_object::jir::types::FieldIdx(1),
            ty: U64,
        });
        mu_desc.js.peeled = U64;
        interns.intern_type(mu_desc);

        interns.intern_type(array_desc(ARR_MU4, MU_U64, 4));
        interns.intern_type(ref_desc(MUT_ARR_MU4, ARR_MU4, true, PointerForm::Thin));
        let mut slice_mu = base_desc(SLICE_MU, TypeKind::Slice(MU_U64), 0);
        slice_mu.layout = LayoutFacts::default();
        slice_mu.js.is_indirect = true;
        interns.intern_type(slice_mu);
        interns.intern_type(ref_desc(
            MUT_SLICE_MU,
            SLICE_MU,
            true,
            PointerForm::FatSlice,
        ));
        let mut raw_mu = base_desc(
            RAW_MUT_MU,
            TypeKind::RawPointer {
                pointee: MU_U64,
                mutable: true,
            },
            4,
        );
        raw_mu.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(raw_mu);

        let mut b = FuncBuilder::new(item(400), sig(vec![U64], U64));
        let entry = FuncBuilder::ENTRY;
        let seed = b.param(U64, NO_ORIGIN);
        let uninit_arr = b.op(entry, OpKind::Const(ConstTree::Unit), ARR_MU4, NO_ORIGIN);
        let arr_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(uninit_arr),
                path: Vec::new(),
                mutable: true,
            },
            MUT_ARR_MU4,
            NO_ORIGIN,
        );
        let slice_ref = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: arr_ref,
                from: MUT_ARR_MU4,
                to: MUT_SLICE_MU,
            },
            MUT_SLICE_MU,
            NO_ORIGIN,
        );
        let len = b.op(
            entry,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice_ref,
                ty: MUT_SLICE_MU,
            },
            USIZE,
            NO_ORIGIN,
        );
        let base_ptr = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: slice_ref,
                from: MUT_SLICE_MU,
                to: RAW_MUT_MU,
            },
            RAW_MUT_MU,
            NO_ORIGIN,
        );
        let zero_u = usize_const(&mut b, entry, 0);
        let bb_hdr = b.block();
        let i = b.block_param(bb_hdr, USIZE, NO_ORIGIN);
        let bb_body = b.block();
        let bb_exit = b.block();
        b.terminate(entry, RTerm::Goto(BlockTarget::new(bb_hdr, vec![zero_u])));

        let cond = b.op(
            bb_hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: len,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            bb_hdr,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::bare(1, bb_body)],
                default: BlockTarget::bare(bb_exit),
            },
        );

        let i64_val = b.op(
            bb_body,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: i,
                from: USIZE,
                to: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let shifted = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: seed,
                r: i64_val,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let elem_val = b.op(
            bb_body,
            OpKind::Aggregate {
                ty: MU_U64,
                variant: 0,
                active_field: Some(1),
                fields: vec![shifted],
            },
            MU_U64,
            NO_ORIGIN,
        );
        let elem_ptr = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: base_ptr,
                r: i,
                ty: RAW_MUT_MU,
            },
            RAW_MUT_MU,
            NO_ORIGIN,
        );
        b.effect(
            bb_body,
            OpKind::StoreThrough {
                ptr: elem_ptr,
                v: elem_val,
            },
            NO_ORIGIN,
        );
        let one_u = usize_const(&mut b, bb_body, 1);
        let next_i = b.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one_u,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(bb_body, RTerm::Goto(BlockTarget::new(bb_hdr, vec![next_i])));

        let init_arr = b.op(
            bb_exit,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: uninit_arr,
                from: ARR_MU4,
                to: ARR_U64_4,
            },
            ARR_U64_4,
            NO_ORIGIN,
        );
        let mut acc: Option<ValueId> = None;
        for k in 0..4u64 {
            let pk = b.op(
                bb_exit,
                OpKind::BorrowView {
                    root: Root::Value(init_arr),
                    path: vec![Proj::ConstantIndex {
                        offset: k,
                        min_length: 4,
                        from_end: false,
                    }],
                    mutable: false,
                },
                REF_U64,
                NO_ORIGIN,
            );
            let vk = b.op(bb_exit, OpKind::Deref(pk), U64, NO_ORIGIN);
            acc = Some(match acc {
                None => vk,
                Some(prev) => b.op(
                    bb_exit,
                    OpKind::Binary {
                        op: BinaryOp::BitXor,
                        l: prev,
                        r: vk,
                        ty: U64,
                    },
                    U64,
                    NO_ORIGIN,
                ),
            });
        }
        b.terminate(bb_exit, RTerm::Return(acc));
        let func = b.finish();
        let js = lower_fn("mu_from_fn", &func, &interns, Profile::ReleaseSpeed);

        assert!(
            js.contains("new Int32Array(4)"),
            "MaybeUninit<[u64; 4]> loop must scalarize into Int32Array pair:\n{js}"
        );
        // Only the entry param unpack (2 `asIntN` for lo+hi) + final return repack (`<< 32n`)
        // should touch BigInt; zero BigInt ops for array init, element stores, or transmute transfer!
        assert_eq!(
            js.matches("asIntN").count(),
            2,
            "expected only 2 BigInt.asIntN (entry param lo/hi unpack), zero in array/transfer:\n{js}"
        );
        assert_eq!(
            js.matches("<< 32n").count(),
            1,
            "expected only 1 << 32n (return ABI), zero in array/transfer:\n{js}"
        );
        assert!(
            !js.contains("BigUint64Array"),
            "must not allocate BigUint64Array:\n{js}"
        );

        let script = format!(
            r#"{js}
for (const s of [0n, 1n, 0xffffffffn, 0xdeadbeefcafebaben, 0xfffffffffffffffen]) {{
  let exp = 0n;
  for (let k = 0n; k < 4n; k++) exp ^= BigInt.asUintN(64, s + k);
  const got = mu_from_fn(s);
  if (got !== exp) throw new Error(`seed=${{s}} got=${{got}} exp=${{exp}}`);
}}"#
        );
        run_node(
            "pair_array_maybe_uninit_slice_offset_and_transmute_transfer",
            &script,
        );
    }

    #[test]
    fn mul_pair_inlined_chain_materializes_hi_and_caches_u16_halves() {
        const U32: TypeId = TypeId(46);
        let mut interns = test_interns();
        interns.intern_type(int_desc(U32, false, 32, IntRepr::Number));

        let mut b = FuncBuilder::new(item(401), sig(vec![U32, U32, U32, U32], U64));
        let entry = FuncBuilder::ENTRY;
        let h0 = b.param(U32, NO_ORIGIN);
        let h1 = b.param(U32, NO_ORIGIN);
        let r0 = b.param(U32, NO_ORIGIN);
        let r1 = b.param(U32, NO_ORIGIN);
        let widen = |b: &mut FuncBuilder, v: ValueId| {
            b.op(
                entry,
                OpKind::Cast {
                    kind: CastKind::IntToInt,
                    v,
                    from: U32,
                    to: U64,
                },
                U64,
                NO_ORIGIN,
            )
        };
        let h0w = widen(&mut b, h0);
        let h1w = widen(&mut b, h1);
        let r0w = widen(&mut b, r0);
        let r1w = widen(&mut b, r1);
        let mul = |b: &mut FuncBuilder, l: ValueId, r: ValueId| {
            b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Mul,
                    l,
                    r,
                    ty: U64,
                },
                U64,
                NO_ORIGIN,
            )
        };
        let add = |b: &mut FuncBuilder, l: ValueId, r: ValueId| {
            b.op(
                entry,
                OpKind::Binary {
                    op: BinaryOp::Add,
                    l,
                    r,
                    ty: U64,
                },
                U64,
                NO_ORIGIN,
            )
        };
        let p00 = mul(&mut b, h0w, r0w);
        let p11 = mul(&mut b, h1w, r1w);
        let d0 = add(&mut b, p00, p11);
        let p01 = mul(&mut b, h0w, r1w);
        let p10 = mul(&mut b, h1w, r0w);
        let d1 = add(&mut b, p01, p10);
        let out = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: d0,
                r: d1,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(out)));
        let func = b.finish();
        let js = lower_fn("widening_mul_chain", &func, &interns, Profile::ReleaseSpeed);

        // Exact 2-op IEEE-754 + Math.imul widening u32*u32->u64 emits zero 16-bit splits and
        // exactly 1 Math.imul per multiply (4 total across the 4 multiplies).
        assert!(
            !js.contains("& 65535") && !js.contains(">>> 16"),
            "exact 2-op mul_pair must emit zero 16-bit splits:\n{js}"
        );
        let imul_count = js.matches("Math.imul").count();
        assert_eq!(
            imul_count, 4,
            "expected exactly 4 Math.imul calls for 4 widening u32*u32->u64 multiplies (got {imul_count}):\n{js}"
        );
        assert!(
            !js.contains("$__mires_i64_mul"),
            "ReleaseSpeed should inline 64-bit multiplies:\n{js}"
        );

        let script = format!(
            r#"{js}
const vals = [0, 1, 0xffff, 0x10000, 0x7fffffff, 0x80000000, 0xdeadbeef, 0xffffffff];
for (const h0 of vals) {{
  for (const r0 of [0, 0x12345678, 0xffffffff]) {{
    const h1 = (h0 ^ 0x55aa33cc) >>> 0;
    const r1 = (r0 ^ 0x99887766) >>> 0;
    const d0 = BigInt.asUintN(64, BigInt(h0) * BigInt(r0) + BigInt(h1) * BigInt(r1));
    const d1 = BigInt.asUintN(64, BigInt(h0) * BigInt(r1) + BigInt(h1) * BigInt(r0));
    const exp = d0 ^ d1;
    const got = widening_mul_chain(h0, h1, r0, r1);
    if (got !== exp) throw new Error(`mismatch h0=${{h0}} r0=${{r0}} got=${{got}} exp=${{exp}}`);
  }}
}}"#
        );
        run_node(
            "mul_pair_inlined_chain_materializes_hi_and_caches_u16_halves",
            &script,
        );
    }

    #[test]
    fn be_bytes_bswap_transmute_fusion_64_and_32() {
        const U8: TypeId = TypeId(47);
        const U32: TypeId = TypeId(48);
        const ARR_U8_8: TypeId = TypeId(49);
        const ARR_U8_4: TypeId = TypeId(50);

        let mut interns = test_interns();
        let bswap_sym = interns.intern_str("bswap");
        interns.intern_type(int_desc(U8, false, 8, IntRepr::Number));
        interns.intern_type(int_desc(U32, false, 32, IntRepr::Number));
        let mut a8 = base_desc(
            ARR_U8_8,
            TypeKind::Array {
                element: U8,
                length: 8,
            },
            8,
        );
        a8.js.is_indirect = true;
        a8.js.needs_clone = true;
        a8.js.byte_element = true;
        interns.intern_type(a8);
        let mut a4 = base_desc(
            ARR_U8_4,
            TypeKind::Array {
                element: U8,
                length: 4,
            },
            4,
        );
        a4.js.is_indirect = true;
        a4.js.needs_clone = true;
        a4.js.byte_element = true;
        interns.intern_type(a4);

        // 1. u64::from_be_bytes: bswap(transmute([u8; 8] -> u64))
        let mut b_f64 = FuncBuilder::new(item(410), sig(vec![ARR_U8_8], U64));
        let bytes8 = b_f64.param(ARR_U8_8, NO_ORIGIN);
        let ne64 = b_f64.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: bytes8,
                from: ARR_U8_8,
                to: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let be64 = b_f64.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: bswap_sym,
                types: vec![U64],
                fallback: None,
                args: vec![ne64],
                track_caller: CallerLocation::None,
            },
            U64,
            NO_ORIGIN,
        );
        b_f64.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(be64)));
        let js_f64 = lower_fn(
            "from_be64",
            &b_f64.finish(),
            &interns,
            Profile::ReleaseSpeed,
        );
        assert!(
            !js_f64.contains("16711935") && !js_f64.contains("65280"),
            "from_be64 must fuse bswap+transmute with zero bswap bitmasks:\n{js_f64}"
        );
        assert!(
            !js_f64.contains("& 255"),
            "from_be64 on typed [u8; 8] must elide redundant `& 255` masks:\n{js_f64}"
        );

        // 2. u64::to_be_bytes: transmute(bswap(u64) -> [u8; 8])
        let mut b_t64 = FuncBuilder::new(item(411), sig(vec![U64], ARR_U8_8));
        let x64 = b_t64.param(U64, NO_ORIGIN);
        let sw64 = b_t64.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: bswap_sym,
                types: vec![U64],
                fallback: None,
                args: vec![x64],
                track_caller: CallerLocation::None,
            },
            U64,
            NO_ORIGIN,
        );
        let out8 = b_t64.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: sw64,
                from: U64,
                to: ARR_U8_8,
            },
            ARR_U8_8,
            NO_ORIGIN,
        );
        b_t64.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out8)));
        let js_t64 = lower_fn("to_be64", &b_t64.finish(), &interns, Profile::ReleaseSpeed);
        assert!(
            !js_t64.contains("16711935") && !js_t64.contains("65280"),
            "to_be64 must fuse transmute+bswap with zero bswap bitmasks:\n{js_t64}"
        );

        // 3. u32::from_be_bytes: bswap(transmute([u8; 4] -> u32))
        let mut b_f32 = FuncBuilder::new(item(412), sig(vec![ARR_U8_4], U32));
        let bytes4 = b_f32.param(ARR_U8_4, NO_ORIGIN);
        let ne32 = b_f32.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: bytes4,
                from: ARR_U8_4,
                to: U32,
            },
            U32,
            NO_ORIGIN,
        );
        let be32 = b_f32.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: bswap_sym,
                types: vec![U32],
                fallback: None,
                args: vec![ne32],
                track_caller: CallerLocation::None,
            },
            U32,
            NO_ORIGIN,
        );
        b_f32.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(be32)));
        let js_f32 = lower_fn(
            "from_be32",
            &b_f32.finish(),
            &interns,
            Profile::ReleaseSpeed,
        );
        assert!(
            !js_f32.contains("65280") && !js_f32.contains("16711680"),
            "from_be32 must fuse bswap+transmute with zero bswap bitmasks:\n{js_f32}"
        );
        assert!(
            !js_f32.contains("& 255"),
            "from_be32 on typed [u8; 4] must elide redundant `& 255` masks:\n{js_f32}"
        );

        // 4. u32::to_be_bytes: transmute(bswap(u32) -> [u8; 4])
        let mut b_t32 = FuncBuilder::new(item(413), sig(vec![U32], ARR_U8_4));
        let x32 = b_t32.param(U32, NO_ORIGIN);
        let sw32 = b_t32.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: bswap_sym,
                types: vec![U32],
                fallback: None,
                args: vec![x32],
                track_caller: CallerLocation::None,
            },
            U32,
            NO_ORIGIN,
        );
        let out4 = b_t32.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: sw32,
                from: U32,
                to: ARR_U8_4,
            },
            ARR_U8_4,
            NO_ORIGIN,
        );
        b_t32.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out4)));
        let js_t32 = lower_fn("to_be32", &b_t32.finish(), &interns, Profile::ReleaseSpeed);
        assert!(
            !js_t32.contains("65280") && !js_t32.contains("16711680"),
            "to_be32 must fuse transmute+bswap with zero bswap bitmasks:\n{js_t32}"
        );

        let script = format!(
            r#"{js_f64}
{js_t64}
{js_f32}
{js_t32}
const b8 = [0xde, 0xad, 0xbe, 0xef, 0xca, 0xfe, 0xba, 0xbe];
if (from_be64(b8) !== 0xdeadbeefcafebaben) throw new Error("from_be64");
if (JSON.stringify(to_be64(0xdeadbeefcafebaben)) !== JSON.stringify(b8)) throw new Error("to_be64");
if (from_be64([0,0,0,0,0,0,0,1]) !== 1n) throw new Error("from_be64 1");
if (from_be64([0x80,0,0,0,0,0,0,0]) !== 0x8000000000000000n) throw new Error("from_be64 high");
const b4 = [0xfe, 0xed, 0xfa, 0xce];
if (from_be32(b4) !== 0xfeedface) throw new Error("from_be32");
if (JSON.stringify(to_be32(0xfeedface)) !== JSON.stringify(b4)) throw new Error("to_be32");
if (from_be32([0x80, 0x00, 0x00, 0x01]) !== 0x80000001) throw new Error("from_be32 high");"#
        );
        run_node("be_bytes_bswap_transmute_fusion_64_and_32", &script);
    }

    fn lower_fn_with_flat(
        name: &str,
        func: &Func,
        interns: &Interns,
        flat_plan: &crate::plan::flat_i64_array::FlatI64ArrayPlan,
    ) -> String {
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let plan = fuse::plan_raw(func, None, &interns.types, interns, &opts);
        let structured = structure::structure_raw(func, &plan, &interns.types).expect("structure");
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let _plans_1 = crate::lower::WholeProgramPlans {
            flat_i64_array: Some(flat_plan),
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            func,
            &plan,
            &interns.types,
            interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_1,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        for &v in &plan.physical_slots {
            if cx.pair_arrays().is_skipped_decl(v) {
                continue;
            }
            let n = cx.name_of(v).expect("physical slot name");
            cx.bind_expr(
                v,
                mires_jsast::ptr::slot(
                    jsast::id(format!("{n}$buf")),
                    jsast::id(format!("{n}$off")),
                ),
            );
        }
        let mut params = Vec::new();
        let mut param_names = std::collections::HashSet::new();
        let mut unpacked_i64_params = Vec::new();
        for &p in func.params() {
            let pname = cx.name_of(p).expect("param name").to_owned();
            if cx.is_i64_pair_value(p) {
                let (lo, hi) = pair_names(&pname);
                cx.bind_pair(p, I64PairExpr::from_names(lo.clone(), hi.clone()));
                unpacked_i64_params.push((pname.clone(), lo, hi));
            }
            param_names.insert(pname.clone());
            params.push(pname);
        }
        cx.set_formal_param_names(param_names.clone());
        let (mut body, structure_temps) =
            crate::lower::js::emit::emit(&mut cx, structured.region).expect("emit with flat");
        let mut decls: Vec<(String, Option<Expr>)> = Vec::new();
        let mut declared = std::collections::HashSet::new();
        for (canonical, lo, hi) in unpacked_i64_params {
            let (lo_e, hi_e) = BigIntExpr::from_bigint(jsast::id(canonical))
                .unpack_to_pair()
                .into_pair();
            body.insert(0, jsast::assign_stmt(jsast::AssignTarget::ident(&hi), hi_e));
            body.insert(0, jsast::assign_stmt(jsast::AssignTarget::ident(&lo), lo_e));
            for lane in [lo, hi] {
                if declared.insert(lane.clone()) {
                    decls.push((lane, None));
                }
            }
        }
        for &v in &plan.declared_order {
            if cx.pair_arrays().is_skipped_decl(v) {
                continue;
            }
            let vname = cx.name_of(v).expect("declared value name");
            if cx.is_i64_pair_value(v) {
                let (lo, hi) = pair_names(vname);
                for lane in [lo, hi] {
                    if !param_names.contains(&lane) && declared.insert(lane.clone()) {
                        decls.push((lane, None));
                    }
                }
            } else if param_names.contains(vname) {
                continue;
            } else if plan.physical_slots.contains(&v) {
                for suffix in ["$buf", "$off"] {
                    let lane = format!("{vname}{suffix}");
                    if declared.insert(lane.clone()) {
                        decls.push((lane, None));
                    }
                }
            } else if declared.insert(vname.to_owned()) {
                decls.push((vname.to_owned(), None));
            }
        }
        for (cell, cname) in &plan.cell_names {
            if cx.pair_arrays().get(PairArrayRoot::Cell(*cell)).is_some()
                || param_names.contains(cname)
                || !declared.insert(cname.clone())
            {
                continue;
            }
            decls.push((cname.clone(), None));
        }
        for info in cx.pair_arrays().arrays.values() {
            match &info.storage {
                PairArrayStorage::ScalarSlots { slots } => {
                    for (lo, hi) in slots.values() {
                        for lane in [lo, hi] {
                            if declared.insert(lane.clone()) {
                                decls.push((lane.clone(), None));
                            }
                        }
                    }
                }
                PairArrayStorage::TypedArrays { lo_arr, hi_arr } => {
                    for lane in [lo_arr, hi_arr] {
                        if declared.insert(lane.clone()) {
                            decls.push((lane.clone(), None));
                        }
                    }
                }
                PairArrayStorage::InterleavedTypedArray { arr } => {
                    if declared.insert(arr.clone()) {
                        decls.push((arr.clone(), None));
                    }
                }
            }
        }
        for t in cx.temps().into_iter().chain(structure_temps) {
            if declared.insert(t.clone()) {
                decls.push((t, None));
            }
        }
        if !decls.is_empty() {
            body.insert(0, jsast::lets(decls));
        }
        jsast::stmt_to_string(&jsast::function(name, params, body))
    }

    const FLAT_ARR_U64_8: TypeId = TypeId(700);
    const FLAT_REF_ARR8: TypeId = TypeId(701);
    const FLAT_MUT_ARR8: TypeId = TypeId(702);
    const FLAT_SLICE_U64: TypeId = TypeId(703);
    const FLAT_REF_SLICE_U64: TypeId = TypeId(704);
    const FLAT_STATE_BOX: TypeId = TypeId(705);
    const FLAT_MUT_STATE_BOX: TypeId = TypeId(706);

    fn flat_i64_test_fixture() -> (Interns, crate::plan::flat_i64_array::FlatI64ArrayPlan) {
        let mut interns = test_interns();
        let f_state = interns.intern_str("state");
        let s_name = interns.intern_str("FlatStateBox");
        interns.intern_type(array_desc(FLAT_ARR_U64_8, U64, 8));
        interns.intern_type(ref_desc(
            FLAT_REF_ARR8,
            FLAT_ARR_U64_8,
            false,
            PointerForm::Thin,
        ));
        interns.intern_type(ref_desc(
            FLAT_MUT_ARR8,
            FLAT_ARR_U64_8,
            true,
            PointerForm::Thin,
        ));
        let mut sl = base_desc(FLAT_SLICE_U64, TypeKind::Slice(U64), 8);
        sl.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(8).unwrap());
        sl.js.is_indirect = true;
        interns.intern_type(sl);
        interns.intern_type(ref_desc(
            FLAT_REF_SLICE_U64,
            FLAT_SLICE_U64,
            false,
            PointerForm::FatSlice,
        ));
        let st_fields = vec![FieldDescriptor {
            key: FieldKey::Name(f_state),
            ty: FLAT_ARR_U64_8,
            offset: 0,
        }];
        let mut st = base_desc(
            FLAT_STATE_BOX,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 705,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_name,
                    fields: mires_object::index_vec::IndexVec::from(st_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            64,
        );
        st.js.is_indirect = true;
        st.js.needs_clone = true;
        interns.intern_type(st);
        interns.intern_type(ref_desc(
            FLAT_MUT_STATE_BOX,
            FLAT_STATE_BOX,
            true,
            PointerForm::Thin,
        ));

        let mut infos = std::collections::BTreeMap::new();
        infos.insert(
            FLAT_ARR_U64_8,
            crate::plan::flat_i64_array::FlatI64ArrayInfo {
                len: 8,
                signed: false,
                elem_ty: U64,
            },
        );
        infos.insert(
            ARR_U64_16,
            crate::plan::flat_i64_array::FlatI64ArrayInfo {
                len: 16,
                signed: false,
                elem_ty: U64,
            },
        );
        (
            interns,
            crate::plan::flat_i64_array::FlatI64ArrayPlan::from_infos(infos),
        )
    }

    #[test]
    fn interleaved_flat_ref_compress_and_ptr_metadata_are_bigint_free_and_bit_exact() {
        let (interns, flat_plan) = flat_i64_test_fixture();

        // `compress_round(state: &mut [u64; 8], block: &[u64; 16], idx: usize) -> usize`:
        // unpacks `*state` into local `ScalarSlots`, reads const `block[3]` + dynamic
        // `block[idx]`, updates `s[0]` and `s[7]`, writes `*state = s`, returns `state.len()`.
        let mut b1 = FuncBuilder::new(item(710), sig(vec![FLAT_MUT_ARR8, REF_ARR16, USIZE], USIZE));
        let state = b1.param(FLAT_MUT_ARR8, NO_ORIGIN);
        let block = b1.param(REF_ARR16, NO_ORIGIN);
        let idx = b1.param(USIZE, NO_ORIGIN);
        let s_cell = b1.cell(FLAT_ARR_U64_8, false, NO_ORIGIN);
        b1.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(s_cell), NO_ORIGIN);
        let init_v = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Deref(state),
            FLAT_ARR_U64_8,
            NO_ORIGIN,
        );
        b1.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: s_cell,
                v: init_v,
            },
            NO_ORIGIN,
        );
        let p_b3 = b1.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(block),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 3,
                        min_length: 16,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let v_b3 = b1.op(FuncBuilder::ENTRY, OpKind::Deref(p_b3), U64, NO_ORIGIN);
        let p_bi = b1.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(block),
                path: vec![Proj::Deref, Proj::Index(idx)],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let v_bi = b1.op(FuncBuilder::ENTRY, OpKind::Deref(p_bi), U64, NO_ORIGIN);
        let p_s0 = b1.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(s_cell),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 8,
                    from_end: false,
                }],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        let v_s0 = b1.op(FuncBuilder::ENTRY, OpKind::Deref(p_s0), U64, NO_ORIGIN);
        let sum1 = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v_s0,
                r: v_b3,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let sum2 = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: sum1,
                r: v_bi,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b1.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: p_s0, v: sum2 },
            NO_ORIGIN,
        );
        let p_s7 = b1.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(s_cell),
                path: vec![Proj::ConstantIndex {
                    offset: 7,
                    min_length: 8,
                    from_end: false,
                }],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        let v_s7 = b1.op(FuncBuilder::ENTRY, OpKind::Deref(p_s7), U64, NO_ORIGIN);
        let x7 = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: v_s7,
                r: sum2,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b1.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: p_s7, v: x7 },
            NO_ORIGIN,
        );
        let out_s = b1.op(
            FuncBuilder::ENTRY,
            OpKind::CellLoad(s_cell),
            FLAT_ARR_U64_8,
            NO_ORIGIN,
        );
        b1.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough {
                ptr: state,
                v: out_s,
            },
            NO_ORIGIN,
        );
        let as_slice = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: state,
                from: FLAT_MUT_ARR8,
                to: FLAT_REF_SLICE_U64,
            },
            FLAT_REF_SLICE_U64,
            NO_ORIGIN,
        );
        let sl_len = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Unary {
                op: mires_object::jir::semantic::UnaryOp::PtrMetadata,
                v: as_slice,
                ty: FLAT_REF_SLICE_U64,
            },
            USIZE,
            NO_ORIGIN,
        );
        b1.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sl_len)));
        let js_compress = lower_fn_with_flat("compress_round", &b1.finish(), &interns, &flat_plan);
        assert!(
            !js_compress.contains("BigInt")
                && !js_compress.contains("asIntN")
                && !js_compress.contains(".slice("),
            "compress_round must emit zero BigInts and zero .slice():\n{js_compress}"
        );

        let script = format!(
            r#"{js_compress}
function toInterleaved(vals) {{
  const out = new Int32Array(vals.length * 2);
  for (let i = 0; i < vals.length; i++) {{
    out[2 * i] = Number(BigInt.asIntN(32, vals[i]));
    out[2 * i + 1] = Number(BigInt.asIntN(32, vals[i] >> 32n));
  }}
  return out;
}}
function readU64(arr, i) {{
  return (BigInt(arr[2 * i + 1] >>> 0) << 32n) | BigInt(arr[2 * i] >>> 0);
}}
const stVals = [
  0x6a09e667f3bcc908n, 0xbb67ae8584caa73bn, 0x3c6ef372fe94f82bn, 0xa54ff53a5f1d36f1n,
  0x510e527fade682d1n, 0x9b05688c2b3e6c1fn, 0x1f83d9abfb41bd6bn, 0x5be0cd19137e2179n,
];
const blkVals = Array.from({{ length: 16 }}, (_, i) => (BigInt(i + 1) << 33n) | 0xfffffff0n);
const st = toInterleaved(stVals);
const blk = toInterleaved(blkVals);
const len = compress_round(st, blk, 11);
if (len !== 8) throw new Error("expected len 8, got " + len);
const exp0 = BigInt.asUintN(64, stVals[0] + blkVals[3] + blkVals[11]);
const exp7 = BigInt.asUintN(64, stVals[7] ^ exp0);
if (readU64(st, 0) !== exp0) throw new Error("st[0] mismatch: " + readU64(st, 0).toString(16));
if (readU64(st, 7) !== exp7) throw new Error("st[7] mismatch: " + readU64(st, 7).toString(16));
for (let k = 1; k <= 6; k++) {{
  if (readU64(st, k) !== stVals[k]) throw new Error("st[" + k + "] clobbered");
}}"#
        );
        run_node("interleaved_flat_ref_compress", &script);
    }

    #[test]
    fn interleaved_flat_ref_place_prefix_self_update_and_whole_stores_are_bit_exact() {
        let (interns, flat_plan) = flat_i64_test_fixture();

        // 1. `self_update(ctx: &mut FlatStateBox, i: usize, j: usize)`:
        //    dynamic self-update `ctx.state[i] = ctx.state[i] + ctx.state[j]` via `PlacePrefix`.
        let mut b2 = FuncBuilder::new(item(711), sig(vec![FLAT_MUT_STATE_BOX, USIZE, USIZE], UNIT));
        let ctx = b2.param(FLAT_MUT_STATE_BOX, NO_ORIGIN);
        let pi = b2.param(USIZE, NO_ORIGIN);
        let pj = b2.param(USIZE, NO_ORIGIN);
        let ptr_i = b2.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(ctx),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: FLAT_ARR_U64_8,
                    },
                    Proj::Index(pi),
                ],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        let ptr_j = b2.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(ctx),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: FLAT_ARR_U64_8,
                    },
                    Proj::Index(pj),
                ],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let vi = b2.op(FuncBuilder::ENTRY, OpKind::Deref(ptr_i), U64, NO_ORIGIN);
        let vj = b2.op(FuncBuilder::ENTRY, OpKind::Deref(ptr_j), U64, NO_ORIGIN);
        let added = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: vi,
                r: vj,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b2.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough {
                ptr: ptr_i,
                v: added,
            },
            NO_ORIGIN,
        );
        b2.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let js_self_upd = lower_fn_with_flat("self_update", &b2.finish(), &interns, &flat_plan);
        assert!(
            !js_self_upd.contains("BigInt") && !js_self_upd.contains("asIntN"),
            "self_update must emit zero BigInts:\n{js_self_upd}"
        );

        // 2. `copy_set(dst: &mut [u64; 8], src: [u64; 8])` and `zero_state(dst: &mut [u64; 8])`
        let mut b3 = FuncBuilder::new(item(712), sig(vec![FLAT_MUT_ARR8, FLAT_ARR_U64_8], UNIT));
        let d3 = b3.param(FLAT_MUT_ARR8, NO_ORIGIN);
        let s3 = b3.param(FLAT_ARR_U64_8, NO_ORIGIN);
        b3.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: d3, v: s3 },
            NO_ORIGIN,
        );
        b3.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let js_copy_set = lower_fn_with_flat("copy_set", &b3.finish(), &interns, &flat_plan);
        assert!(
            js_copy_set.contains(".set(") && !js_copy_set.contains("BigInt"),
            "copy_set must emit .set() with zero BigInts:\n{js_copy_set}"
        );

        let mut b4 = FuncBuilder::new(item(713), sig(vec![FLAT_MUT_ARR8], UNIT));
        let d4 = b4.param(FLAT_MUT_ARR8, NO_ORIGIN);
        let z64 = u64_const(&mut b4, FuncBuilder::ENTRY, 0);
        let rep = b4.op(
            FuncBuilder::ENTRY,
            OpKind::Repeat { v: z64, count: 8 },
            FLAT_ARR_U64_8,
            NO_ORIGIN,
        );
        b4.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: d4, v: rep },
            NO_ORIGIN,
        );
        b4.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let js_zero = lower_fn_with_flat("zero_state", &b4.finish(), &interns, &flat_plan);
        assert!(
            js_zero.contains(".fill(0)") && !js_zero.contains("BigInt"),
            "zero_state must emit .fill(0) with zero BigInts:\n{js_zero}"
        );

        let script = format!(
            r#"{js_self_upd}
{js_copy_set}
{js_zero}
function toInterleaved(vals) {{
  const out = new Int32Array(vals.length * 2);
  for (let i = 0; i < vals.length; i++) {{
    out[2 * i] = Number(BigInt.asIntN(32, vals[i]));
    out[2 * i + 1] = Number(BigInt.asIntN(32, vals[i] >> 32n));
  }}
  return out;
}}
function readU64(arr, i) {{
  return (BigInt(arr[2 * i + 1] >>> 0) << 32n) | BigInt(arr[2 * i] >>> 0);
}}
const stVals = [
  0x6a09e667f3bcc908n, 0xbb67ae8584caa73bn, 0x3c6ef372fe94f82bn, 0xa54ff53a5f1d36f1n,
  0x510e527fade682d1n, 0x9b05688c2b3e6c1fn, 0x1f83d9abfb41bd6bn, 0x5be0cd19137e2179n,
];
const box = {{ state: toInterleaved(stVals) }};
self_update(box, 2, 2);
const expSelf = BigInt.asUintN(64, stVals[2] + stVals[2]);
if (readU64(box.state, 2) !== expSelf) throw new Error("self_update aliasing mismatch");
self_update(box, 5, 0);
const expDiff = BigInt.asUintN(64, stVals[5] + stVals[0]);
if (readU64(box.state, 5) !== expDiff) throw new Error("self_update distinct mismatch");

const dst = new Int32Array(16);
copy_set(dst, box.state);
for (let k = 0; k < 16; k++) if (dst[k] !== box.state[k]) throw new Error("copy_set mismatch at " + k);
zero_state(dst);
for (let k = 0; k < 16; k++) if (dst[k] !== 0) throw new Error("zero_state mismatch at " + k);"#
        );
        run_node(
            "interleaved_flat_ref_place_prefix_and_whole_stores",
            &script,
        );
    }

    #[test]
    fn flat_ref_deref_transfer_is_not_deferred_across_intervening_write() {
        let (interns, flat_plan) = flat_i64_test_fixture();
        let mut b = FuncBuilder::new(item(714), sig(vec![FLAT_MUT_ARR8], U64));
        let st = b.param(FLAT_MUT_ARR8, NO_ORIGIN);
        let copy = b.op(
            FuncBuilder::ENTRY,
            OpKind::Deref(st),
            FLAT_ARR_U64_8,
            NO_ORIGIN,
        );
        let ep = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(st),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 8,
                        from_end: false,
                    },
                ],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        let c999 = u64_const(&mut b, FuncBuilder::ENTRY, 999);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: ep, v: c999 },
            NO_ORIGIN,
        );
        let cell = b.cell(FLAT_ARR_U64_8, false, NO_ORIGIN);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), NO_ORIGIN);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell, v: copy },
            NO_ORIGIN,
        );
        let r_ptr = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 8,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let r = b.op(FuncBuilder::ENTRY, OpKind::Deref(r_ptr), U64, NO_ORIGIN);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        let func = b.finish();
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let plan = fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let mut defs = IndexVec::from_elem(None, func.values.len());
        for (bi, blk) in func.blocks.iter_enumerated() {
            for (oi, op) in blk.all_ops().enumerate() {
                if let Some(res) = op.result {
                    defs[res] = Some((bi.0, oi as u32));
                }
            }
        }
        let empty_split = std::collections::BTreeSet::new();
        let empty_carried = std::collections::BTreeMap::new();
        let analysis = analyze_i64_function_with_flat(
            &I64AnalysisInputs {
                func: &func,
                plan: &plan,
                table: &interns.types,
                interns: &interns,
                defs: &defs,
                carried_pairs: &empty_carried,
                abi: None,
                target_abi: None,
                i128_limb_values: None,
                split_i64_fields: &empty_split,
            },
            Some(&flat_plan),
        );
        assert!(
            !analysis
                .pair_arrays
                .pair_array_transfers
                .contains_key(&copy),
            "intervening write must prevent deferring Deref(state) past StoreThrough"
        );
        assert!(
            !analysis.pair_arrays.is_skipped_decl(st),
            "FlatRef parameter must never be marked as a skipped decl"
        );
    }

    #[test]
    fn flat_i64_array_aggregate_and_repeat_helpers_emit_valid_int32array_in_node() {
        let interns = test_interns();
        let mut b = FuncBuilder::new(item(720), sig(vec![U64, U64], UNIT));
        let p0 = b.param(U64, NO_ORIGIN);
        let p1 = b.param(U64, NO_ORIGIN);
        let z = u64_const(&mut b, FuncBuilder::ENTRY, 0);
        let all_ones = u64_const(&mut b, FuncBuilder::ENTRY, u64::MAX);
        let mixed = u64_const(&mut b, FuncBuilder::ENTRY, 0x1234_5678_9abc_def0);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = b.finish();
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let plan = fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let summary = ItemSummary::synthetic_available(JsName::from("flat_agg"), None);
        let mut cx = JsCx::new(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            None,
        );
        if cx.env.i64_analysis.bigint_native.len() <= p1.0 as usize {
            cx.env
                .i64_analysis
                .bigint_native
                .resize(p1.0 as usize + 1, false);
        }
        cx.env.i64_analysis.bigint_native[p0] = false;
        cx.bind_pair(p0, I64PairExpr::from_names("p0_lo", "p0_hi"));
        // Make p1 exercise the BigInt fallback path when an operand is bigint_native.
        cx.env.i64_analysis.bigint_native[p1] = true;
        cx.bind_expr(p1, jsast::id("p1_big"));

        let info2 = crate::plan::flat_i64_array::FlatI64ArrayInfo {
            len: 2,
            signed: false,
            elem_ty: U64,
        };
        let info4 = crate::plan::flat_i64_array::FlatI64ArrayInfo {
            len: 4,
            signed: false,
            elem_ty: U64,
        };
        let info20 = crate::plan::flat_i64_array::FlatI64ArrayInfo {
            len: 20,
            signed: false,
            elem_ty: U64,
        };

        let agg_zero = cx
            .lower_flat_i64_array_aggregate(info2, &[z, z])
            .expect("agg zero");
        let agg_mix = cx
            .lower_flat_i64_array_aggregate(info2, &[p0, p1])
            .expect("agg mix");
        let rep_zero = cx.lower_flat_i64_array_repeat(info4, z).expect("rep zero");
        let rep_ones = cx
            .lower_flat_i64_array_repeat(info4, all_ones)
            .expect("rep ones");
        let rep_small = cx
            .lower_flat_i64_array_repeat(info4, mixed)
            .expect("rep small");
        let rep_large = cx
            .lower_flat_i64_array_repeat(info20, p0)
            .expect("rep large");

        assert_eq!(jsast::expr_to_string(&agg_zero), "new Int32Array(4)");
        assert_eq!(jsast::expr_to_string(&rep_zero), "new Int32Array(8)");
        assert_eq!(
            jsast::expr_to_string(&rep_ones),
            "new Int32Array(8).fill(-1)"
        );
        let agg_mix_js = jsast::expr_to_string(&agg_mix);
        let rep_large_js = jsast::expr_to_string(&rep_large);
        assert!(
            agg_mix_js.contains("p0_lo") && agg_mix_js.contains("p0_hi"),
            "paired operand p0 must emit directly without BigInt unpack: {agg_mix_js}"
        );
        assert!(
            !rep_large_js.contains("BigInt"),
            "large repeat of paired operand must emit ZERO BigInt: {rep_large_js}"
        );

        let script = format!(
            r#"const p0_lo = {p0_lo}, p0_hi = {p0_hi}, p1_big = 0xfedcba9876543210n;
const a0 = {a0};
const am = {am};
const rz = {rz};
const ro = {ro};
const rs = {rs};
const rl = {rl};
if (a0.length !== 4 || a0.some(v => v !== 0)) throw new Error("a0");
if (am[0] !== p0_lo || am[1] !== p0_hi) throw new Error("am[0]");
if (am[2] !== (0x76543210 | 0) || am[3] !== (0xfedcba98 | 0)) throw new Error("am[1]");
if (rz.length !== 8 || rz.some(v => v !== 0)) throw new Error("rz");
if (ro.length !== 8 || ro.some(v => v !== -1)) throw new Error("ro");
if (rs.length !== 8 || rs[0] !== (0x9abcdef0 | 0) || rs[1] !== 0x12345678 || rs[6] !== rs[0] || rs[7] !== rs[1]) throw new Error("rs");
if (rl.length !== 40 || rl[0] !== p0_lo || rl[1] !== p0_hi || rl[38] !== p0_lo || rl[39] !== p0_hi) throw new Error("rl");"#,
            p0_lo = 0xcafe_babeu32 as i32,
            p0_hi = 0xdead_beefu32 as i32,
            a0 = jsast::expr_to_string(&agg_zero),
            am = jsast::expr_to_string(&agg_mix),
            rz = jsast::expr_to_string(&rep_zero),
            ro = jsast::expr_to_string(&rep_ones),
            rs = jsast::expr_to_string(&rep_small),
            rl = jsast::expr_to_string(&rep_large),
        );
        run_node("flat_i64_array_aggregate_and_repeat", &script);
    }

    fn lower_func_e2e_with_flat(
        name: &str,
        func: Func,
        interns: &Interns,
        flat_plan: &crate::plan::flat_i64_array::FlatI64ArrayPlan,
    ) -> crate::lower::js::function::LoweredOutput {
        use crate::lower::js::function::lower_final_verified;
        use crate::lower::{CallRetargets, FinalPhase, LowerInput, StrWireRepr, WholeProgramPlans};
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::semantic::{Body, BodySemantic, FnBody};

        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let verified = func
            .into_verified::<mires_jir_ssa::repr::PreAbi>(&interns.types)
            .expect("valid SSA IR")
            .into_abi_rewritten_unchanged();
        let js_name = JsName::new(name.to_owned());
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(verified.item))
            .with_abi(Some(verified.sig.abi));
        let body = Body::Function(FnBody {
            item: verified.item,
            signature: verified.sig.clone(),
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let items = crate::lower::js::host::ItemIndex::default();
        let drop_glue = crate::lower::js::host::DropGlueIndex::default();
        let vtables = crate::lower::js::unsize::VtableIndex::default();
        let call_retargets = CallRetargets::default();
        let plans = WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            vtables: &vtables,
            flat_i64_array: Some(flat_plan),
            ..WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            origin_object: None,
            interns,
            table: &interns.types,
            opts: &opts,
            plans: &plans,
            call_retargets: &call_retargets,
            str_repr: StrWireRepr::Bytes,
            ascii: None,
        };
        lower_final_verified(&input, &verified, FinalPhase::default())
            .expect("end-to-end lower_final_verified with FlatI64ArrayPlan succeeds")
    }

    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end MIR fixture exercising state_round, Aggregate, Repeat, Const, Static, and Node verification"
    )]
    #[test]
    fn end_to_end_lower_func_flat_i64_array_state_update_is_bigint_free_and_bit_exact() {
        use crate::lower::js::function::lower_static;
        use crate::lower::{
            CallRetargets, LowerInput, LoweringPhase, StrWireRepr, WholeProgramPlans,
        };
        use mires_object::jir::semantic::{Body, StaticBody};

        let (mut interns, _) = flat_i64_test_fixture();
        const ARR_U64_2: TypeId = TypeId(720);
        const REF_ARR_U64_2: TypeId = TypeId(721);
        interns.intern_type(array_desc(ARR_U64_2, U64, 2));
        interns.intern_type(ref_desc(REF_ARR_U64_2, ARR_U64_2, false, PointerForm::Thin));

        let mut infos = std::collections::BTreeMap::new();
        infos.insert(
            FLAT_ARR_U64_8,
            crate::plan::flat_i64_array::FlatI64ArrayInfo {
                len: 8,
                signed: false,
                elem_ty: U64,
            },
        );
        infos.insert(
            ARR_U64_2,
            crate::plan::flat_i64_array::FlatI64ArrayInfo {
                len: 2,
                signed: false,
                elem_ty: U64,
            },
        );
        let flat_plan = crate::plan::flat_i64_array::FlatI64ArrayPlan::from_infos(infos);

        // 1. `state_round(state: &mut [u64; 8], idx: usize)`:
        //    copies `*state` into a local `[u64; 8]`, updates const index 7 and dynamic `idx`,
        //    and writes `*state = local` back.
        let mut b = FuncBuilder::new(item(730), sig(vec![FLAT_MUT_ARR8, USIZE], UNIT));
        let state = b.param(FLAT_MUT_ARR8, NO_ORIGIN);
        let idx = b.param(USIZE, NO_ORIGIN);
        let local = b.cell(FLAT_ARR_U64_8, false, NO_ORIGIN);
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(local), NO_ORIGIN);
        let init = b.op(
            FuncBuilder::ENTRY,
            OpKind::Deref(state),
            FLAT_ARR_U64_8,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: local,
                v: init,
            },
            NO_ORIGIN,
        );
        let p0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(local),
                path: vec![Proj::ConstantIndex {
                    offset: 0,
                    min_length: 8,
                    from_end: false,
                }],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let v0 = b.op(FuncBuilder::ENTRY, OpKind::Deref(p0), U64, NO_ORIGIN);
        let pd = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(local),
                path: vec![Proj::Index(idx)],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        let vd = b.op(FuncBuilder::ENTRY, OpKind::Deref(pd), U64, NO_ORIGIN);
        let sum = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: v0,
                r: vd,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let k = u64_const(&mut b, FuncBuilder::ENTRY, 0x1234_5678_9abc_def0);
        let mixed = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: sum,
                r: k,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: pd, v: mixed },
            NO_ORIGIN,
        );
        let sh = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 13,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let rot = b.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: interns.intern_str("rotate_left"),
                args: vec![mixed, sh],
                types: vec![U64],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            U64,
            NO_ORIGIN,
        );
        let p7 = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(local),
                path: vec![Proj::ConstantIndex {
                    offset: 7,
                    min_length: 8,
                    from_end: false,
                }],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: p7, v: rot },
            NO_ORIGIN,
        );
        let out_arr = b.op(
            FuncBuilder::ENTRY,
            OpKind::CellLoad(local),
            FLAT_ARR_U64_8,
            NO_ORIGIN,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough {
                ptr: state,
                v: out_arr,
            },
            NO_ORIGIN,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let round_out = lower_func_e2e_with_flat("state_round", b.finish(), &interns, &flat_plan);
        assert_eq!(round_out.ast_verified, crate::opt::witness::enabled());
        let round_js = jsast::stmt_to_string(&round_out.item.decl);
        assert!(
            !round_js.contains("BigInt"),
            "state_round must emit ZERO BigInt:\n{round_js}"
        );

        // 2. `make_and_copy(a: u64, b: u64) -> [u64; 2]` (Aggregate + Copy -> `.slice()`),
        //    `make_repeat(x: u64) -> [u64; 2]` (Repeat), `make_const() -> [u64; 2]` (Const).
        let mut b_agg = FuncBuilder::new(item(731), sig(vec![U64, U64], ARR_U64_2));
        let pa = b_agg.param(U64, NO_ORIGIN);
        let pb = b_agg.param(U64, NO_ORIGIN);
        let arr = b_agg.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: ARR_U64_2,
                variant: 0,
                active_field: None,
                fields: vec![pa, pb],
            },
            ARR_U64_2,
            NO_ORIGIN,
        );
        let arr_copy = b_agg.op(FuncBuilder::ENTRY, OpKind::Copy(arr), ARR_U64_2, NO_ORIGIN);
        b_agg.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(arr_copy)));
        let agg_out =
            lower_func_e2e_with_flat("make_and_copy", b_agg.finish(), &interns, &flat_plan);
        assert_eq!(agg_out.ast_verified, crate::opt::witness::enabled());
        let agg_js = jsast::stmt_to_string(&agg_out.item.decl);
        assert!(
            agg_js.contains("Int32Array"),
            "make_and_copy must construct Int32Array:\n{agg_js}"
        );

        let mut b_rep = FuncBuilder::new(item(732), sig(vec![U64], ARR_U64_2));
        let px = b_rep.param(U64, NO_ORIGIN);
        let rep = b_rep.op(
            FuncBuilder::ENTRY,
            OpKind::Repeat { v: px, count: 2 },
            ARR_U64_2,
            NO_ORIGIN,
        );
        b_rep.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(rep)));
        let rep_out = lower_func_e2e_with_flat("make_repeat", b_rep.finish(), &interns, &flat_plan);
        let rep_js = jsast::stmt_to_string(&rep_out.item.decl);

        let mut b_const = FuncBuilder::new(item(733), sig(vec![], ARR_U64_2));
        let cst = b_const.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 0x0123_4567_89ab_cdef,
                    width: mires_object::jir::types::IntWidth::W64,
                },
                ConstTree::Scalar {
                    bits: u128::from(u64::MAX),
                    width: mires_object::jir::types::IntWidth::W64,
                },
            ])),
            ARR_U64_2,
            NO_ORIGIN,
        );
        b_const.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cst)));
        let const_out =
            lower_func_e2e_with_flat("make_const", b_const.finish(), &interns, &flat_plan);
        let const_js = jsast::stmt_to_string(&const_out.item.decl);
        assert!(
            const_js.contains("Int32Array") && !const_js.contains("BigInt"),
            "make_const must emit interleaved Int32Array with zero BigInt:\n{const_js}"
        );

        // 3. `static FLAT_STATIC: [u64; 2]` lowered via `lower_static_with_plans`.
        let static_name = JsName::new("FLAT_STATIC".to_owned());
        let static_summary = ItemSummary::synthetic_available(static_name.clone(), Some(item(734)));
        let static_body = Body::Static(StaticBody {
            item: item(734),
            ty: ARR_U64_2,
            mutable: false,
            init: ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 0xfeed_face_cafe_babe,
                    width: mires_object::jir::types::IntWidth::W64,
                },
                ConstTree::Scalar {
                    bits: 0,
                    width: mires_object::jir::types::IntWidth::W64,
                },
            ]),
        });
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let items = crate::lower::js::host::ItemIndex::default();
        let drop_glue = crate::lower::js::host::DropGlueIndex::default();
        let vtables = crate::lower::js::unsize::VtableIndex::default();
        let call_retargets = CallRetargets::default();
        let static_plans = WholeProgramPlans {
            items: &items,
            drop_glue: &drop_glue,
            vtables: &vtables,
            flat_i64_array: Some(&flat_plan),
            ..WholeProgramPlans::default()
        };
        let static_input = LowerInput {
            name: &static_name,
            summary: &static_summary,
            body: crate::item::BodyRef::Decoded(&static_body),
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            plans: &static_plans,
            call_retargets: &call_retargets,
            str_repr: StrWireRepr::Bytes,
            ascii: None,
        };
        let static_out = lower_static(
            &static_input,
            LoweringPhase::Final {
                abi: None,
                bigints: None,
            },
        )
        .expect("static lowering succeeds");
        assert_eq!(static_out.ast_verified, crate::opt::witness::enabled());
        let static_js = jsast::stmt_to_string(&static_out.item.decl);
        assert!(
            static_js.contains("Int32Array") && !static_js.contains("BigInt"),
            "static must lower to interleaved Int32Array:\n{static_js}"
        );

        let script = format!(
            r#"{round_js}
{agg_js}
{rep_js}
{const_js}
{static_js}

const MASK = 0xffffffffffffffffn;
function packFlat(arr) {{
  const out = new Int32Array(arr.length * 2);
  for (let i = 0; i < arr.length; i++) {{
    out[2 * i] = Number(BigInt.asIntN(32, arr[i]));
    out[2 * i + 1] = Number(BigInt.asIntN(32, arr[i] >> 32n));
  }}
  return out;
}}
function unpackFlatU64(ta) {{
  const out = [];
  for (let i = 0; i < ta.length; i += 2) {{
    out.push((BigInt(ta[i + 1] >>> 0) << 32n) | BigInt(ta[i] >>> 0));
  }}
  return out;
}}
function rotl64(x, k) {{
  const b = BigInt(k);
  return ((x << b) | (x >> (64n - b))) & MASK;
}}

const initVals = [
  0xffffffffffffffffn,
  0x1111222233334444n,
  0x8000000000000000n,
  0x0123456789abcdefn,
  0x0n,
  0xdeadbeefcafebaben,
  0x7fffffffffffffffn,
  0x55555555aaaaaaaaan & MASK,
];
for (const idx of [0, 1, 2, 3, 4, 5, 6, 7]) {{
  const st = packFlat(initVals);
  state_round(st, idx);
  const exp = initVals.slice();
  const mixed = ((exp[0] + exp[idx]) & MASK) ^ 0x123456789abcdef0n;
  exp[idx] = mixed;
  exp[7] = rotl64(mixed, 13);
  const got = unpackFlatU64(st);
  for (let i = 0; i < 8; i++) {{
    if (got[i] !== exp[i]) {{
      throw new Error(`idx=${{idx}} slot=${{i}}: got=${{got[i].toString(16)}} exp=${{exp[i].toString(16)}}`);
    }}
  }}
}}

const a = make_and_copy(0x123456789abcdef0n, 0xffffffffffffffffn);
if (!(a instanceof Int32Array) || a.length !== 4) throw new Error("make_and_copy shape");
const au = unpackFlatU64(a);
if (au[0] !== 0x123456789abcdef0n || au[1] !== 0xffffffffffffffffn) throw new Error("make_and_copy vals");

const r = make_repeat(0x8000000000000001n);
const ru = unpackFlatU64(r);
if (ru[0] !== 0x8000000000000001n || ru[1] !== 0x8000000000000001n) throw new Error("make_repeat vals");

const c = make_const();
const cu = unpackFlatU64(c);
if (cu[0] !== 0x0123456789abcdefn || cu[1] !== 0xffffffffffffffffn) throw new Error("make_const vals");

const su = unpackFlatU64(FLAT_STATIC);
if (su[0] !== 0xfeedfacecafebaben || su[1] !== 0n) throw new Error("FLAT_STATIC vals");
"#
        );
        run_node("end_to_end_lower_func_flat_i64_array", &script);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end MIR fixture exercising signed/unsigned BigInt external calls, place.rs fallback, and Node verification"
    )]
    #[test]
    fn end_to_end_flat_i64_array_bigint_fallback_and_place_rw_are_bit_exact_in_node() {
        use mires_jir_ssa::repr::RCallee;

        let mut interns = test_interns();
        const ARR_U64_4: TypeId = TypeId(740);
        const MUT_ARR_U64_4: TypeId = TypeId(741);
        const REF_ARR_U64_4: TypeId = TypeId(742);
        const ARR_I64_4: TypeId = TypeId(743);
        const MUT_ARR_I64_4: TypeId = TypeId(744);
        const REF_I64: TypeId = TypeId(745);
        const MUT_I64: TypeId = TypeId(746);

        interns.intern_type(array_desc(ARR_U64_4, U64, 4));
        interns.intern_type(ref_desc(MUT_ARR_U64_4, ARR_U64_4, true, PointerForm::Thin));
        interns.intern_type(ref_desc(REF_ARR_U64_4, ARR_U64_4, false, PointerForm::Thin));
        interns.intern_type(array_desc(ARR_I64_4, I64, 4));
        interns.intern_type(ref_desc(MUT_ARR_I64_4, ARR_I64_4, true, PointerForm::Thin));
        interns.intern_type(ref_desc(REF_I64, I64, false, PointerForm::Slot));
        interns.intern_type(ref_desc(MUT_I64, I64, true, PointerForm::Slot));

        let ext_u64_name = interns.intern_str("ext_u64");
        let ext_i64_name = interns.intern_str("ext_i64");

        let mut infos = std::collections::BTreeMap::new();
        infos.insert(
            ARR_U64_4,
            crate::plan::flat_i64_array::FlatI64ArrayInfo {
                len: 4,
                signed: false,
                elem_ty: U64,
            },
        );
        infos.insert(
            ARR_I64_4,
            crate::plan::flat_i64_array::FlatI64ArrayInfo {
                len: 4,
                signed: true,
                elem_ty: I64,
            },
        );
        let flat_plan = crate::plan::flat_i64_array::FlatI64ArrayPlan::from_infos(infos);

        // Layer A1: `ext_roundtrip_u64(state: &mut [u64; 4], idx: usize)` calling external
        // BigInt-returning `ext_u64` on const `state[0]` and dynamic `state[idx]`.
        let mut b_u = FuncBuilder::new(item(750), sig(vec![MUT_ARR_U64_4, USIZE], UNIT));
        let st_u = b_u.param(MUT_ARR_U64_4, NO_ORIGIN);
        let idx_u = b_u.param(USIZE, NO_ORIGIN);
        let p_u0 = b_u.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(st_u),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        let v_u0 = b_u.op(FuncBuilder::ENTRY, OpKind::Deref(p_u0), U64, NO_ORIGIN);
        let r_u0 = b_u.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(790),
                    link_name: ext_u64_name,
                },
                args: vec![v_u0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U64,
            NO_ORIGIN,
        );
        b_u.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: p_u0, v: r_u0 },
            NO_ORIGIN,
        );
        let p_ud = b_u.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(st_u),
                path: vec![Proj::Deref, Proj::Index(idx_u)],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        let v_ud = b_u.op(FuncBuilder::ENTRY, OpKind::Deref(p_ud), U64, NO_ORIGIN);
        let r_ud = b_u.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(790),
                    link_name: ext_u64_name,
                },
                args: vec![v_ud],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            U64,
            NO_ORIGIN,
        );
        b_u.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: p_ud, v: r_ud },
            NO_ORIGIN,
        );
        b_u.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let ext_u_js = jsast::stmt_to_string(
            &lower_func_e2e_with_flat("ext_roundtrip_u64", b_u.finish(), &interns, &flat_plan)
                .item
                .decl,
        );

        // Layer A2: `ext_roundtrip_i64(state: &mut [i64; 4], idx: usize)` for signed `i64`.
        let mut b_i = FuncBuilder::new(item(751), sig(vec![MUT_ARR_I64_4, USIZE], UNIT));
        let st_i = b_i.param(MUT_ARR_I64_4, NO_ORIGIN);
        let idx_i = b_i.param(USIZE, NO_ORIGIN);
        let p_i0 = b_i.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(st_i),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 4,
                        from_end: false,
                    },
                ],
                mutable: true,
            },
            MUT_I64,
            NO_ORIGIN,
        );
        let v_i0 = b_i.op(FuncBuilder::ENTRY, OpKind::Deref(p_i0), I64, NO_ORIGIN);
        let r_i0 = b_i.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(791),
                    link_name: ext_i64_name,
                },
                args: vec![v_i0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I64,
            NO_ORIGIN,
        );
        b_i.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: p_i0, v: r_i0 },
            NO_ORIGIN,
        );
        let p_id = b_i.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(st_i),
                path: vec![Proj::Deref, Proj::Index(idx_i)],
                mutable: true,
            },
            MUT_I64,
            NO_ORIGIN,
        );
        let v_id = b_i.op(FuncBuilder::ENTRY, OpKind::Deref(p_id), I64, NO_ORIGIN);
        let r_id = b_i.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item(791),
                    link_name: ext_i64_name,
                },
                args: vec![v_id],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            I64,
            NO_ORIGIN,
        );
        b_i.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: p_id, v: r_id },
            NO_ORIGIN,
        );
        b_i.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let ext_i_js = jsast::stmt_to_string(
            &lower_func_e2e_with_flat("ext_roundtrip_i64", b_i.finish(), &interns, &flat_plan)
                .item
                .decl,
        );

        // Layer B: direct `place.rs` `JsPlace::FlatI64Elem` + whole-array `JsPlace::Deref`
        // fallback (completely bypassing `i64_pair`), plus fail-closed checks on escaping
        // element borrows and subslices.
        let mut b_p = FuncBuilder::new(
            item(752),
            sig(
                vec![MUT_ARR_U64_4, REF_ARR_U64_4, MUT_ARR_I64_4, USIZE],
                UNIT,
            ),
        );
        let pu = b_p.param(MUT_ARR_U64_4, NO_ORIGIN);
        let psrc = b_p.param(REF_ARR_U64_4, NO_ORIGIN);
        let pi = b_p.param(MUT_ARR_I64_4, NO_ORIGIN);
        let pidx = b_p.param(USIZE, NO_ORIGIN);
        b_p.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func_p = b_p.finish();
        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let plan_p = fuse::plan_raw(&func_p, None, &interns.types, &interns, &opts);
        let summary_p = ItemSummary::synthetic_available(JsName::from("place_fallback"), None);
        let _plans_2 = crate::lower::WholeProgramPlans {
            flat_i64_array: Some(&flat_plan),
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            &func_p,
            &plan_p,
            &interns.types,
            &interns,
            &opts,
            &summary_p,
            crate::lower::js::TestLowerConfig {
                plans: &_plans_2,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        cx.bind_expr(pu, jsast::id("u_arr"));
        cx.bind_expr(psrc, jsast::id("src_arr"));
        cx.bind_expr(pi, jsast::id("i_arr"));
        cx.bind_expr(pidx, jsast::id("idx"));

        let u_const_walk = cx
            .walk_place(
                &Root::Value(pu),
                &[
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 2,
                        min_length: 4,
                        from_end: false,
                    },
                ],
            )
            .expect("walk u64 const elem");
        assert!(matches!(
            u_const_walk.place,
            crate::lower::js::place::JsPlace::FlatI64Elem { signed: false, .. }
        ));
        let u_const_read = cx.read_place(&u_const_walk.place);
        let u_const_write = cx
            .write_place(u_const_walk.place, U64, jsast::id("u_val"))
            .expect("write u64 const elem");

        let i_dyn_walk = cx
            .walk_place(&Root::Value(pi), &[Proj::Deref, Proj::Index(pidx)])
            .expect("walk i64 dyn elem");
        assert!(matches!(
            i_dyn_walk.place,
            crate::lower::js::place::JsPlace::FlatI64Elem { signed: true, .. }
        ));
        let i_dyn_read = cx.read_place(&i_dyn_walk.place);
        let i_dyn_write = cx
            .write_place(i_dyn_walk.place, I64, jsast::id("i_val"))
            .expect("write i64 dyn elem");

        let whole_walk = cx
            .walk_place(&Root::Value(pu), &[Proj::Deref])
            .expect("walk whole flat array");
        let whole_write = cx
            .write_place(whole_walk.place, ARR_U64_4, jsast::id("src_arr"))
            .expect("write whole flat array");
        let whole_write_js = whole_write
            .iter()
            .map(jsast::stmt_to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            whole_write_js.contains("u_arr.set(src_arr)"),
            "whole-array Deref write must emit .set(): {whole_write_js}"
        );

        // Fail-closed checks: escaping element borrow and Subslice must decline cleanly.
        assert!(
            cx.borrow_view(&Root::Value(pu), &[Proj::Deref, Proj::Index(pidx)], true)
                .is_err(),
            "escaping borrow of FlatI64Array element must fail closed"
        );
        assert!(
            cx.walk_place(
                &Root::Value(pu),
                &[
                    Proj::Deref,
                    Proj::Subslice {
                        from: 0,
                        to: 2,
                        from_end: false,
                    }
                ],
            )
            .is_err(),
            "Subslice of committed FlatI64Array must fail closed"
        );

        let place_temps: Vec<(String, Option<Expr>)> =
            cx.temps().into_iter().map(|t| (t, None)).collect();
        let mut place_body = Vec::new();
        if !place_temps.is_empty() {
            place_body.push(jsast::lets(place_temps));
        }
        place_body.push(jsast::let_("got_u", u_const_read));
        place_body.extend(u_const_write);
        place_body.push(jsast::let_("got_i", i_dyn_read));
        place_body.extend(i_dyn_write);
        place_body.push(jsast::ret(jsast::array(vec![
            jsast::id("got_u"),
            jsast::id("got_i"),
        ])));
        let place_fn_js = jsast::stmt_to_string(&jsast::function(
            "place_rw",
            vec![
                "u_arr".to_owned(),
                "i_arr".to_owned(),
                "idx".to_owned(),
                "u_val".to_owned(),
                "i_val".to_owned(),
            ],
            place_body,
        ));

        let script = format!(
            r#"const seenU = [];
const seenI = [];
function ext_u64(v) {{
  if (typeof v !== "bigint") throw new Error("expected bigint for u64");
  seenU.push(v);
  return BigInt.asUintN(64, v ^ 0x123456789abcdef0n);
}}
function ext_i64(v) {{
  if (typeof v !== "bigint") throw new Error("expected bigint for i64");
  seenI.push(v);
  return BigInt.asIntN(64, v ^ -1n);
}}
{ext_u_js}
{ext_i_js}
{place_fn_js}

function packFlat(arr) {{
  const out = new Int32Array(arr.length * 2);
  for (let i = 0; i < arr.length; i++) {{
    out[2 * i] = Number(BigInt.asIntN(32, arr[i]));
    out[2 * i + 1] = Number(BigInt.asIntN(32, arr[i] >> 32n));
  }}
  return out;
}}
function unpackU64(ta, i) {{
  return (BigInt(ta[2 * i + 1] >>> 0) << 32n) | BigInt(ta[2 * i] >>> 0);
}}
function unpackI64(ta, i) {{
  return (BigInt(ta[2 * i + 1]) << 32n) | BigInt(ta[2 * i] >>> 0);
}}

const U64_EDGES = [0n, 0xffffffffffffffffn, 0x8000000000000000n, 0x123456789abcdef0n];
const I64_EDGES = [0n, -1n, -0x8000000000000000n, 0x7fffffffffffffffn];

const su = packFlat(U64_EDGES);
ext_roundtrip_u64(su, 3);
if (seenU[0] !== 0n || seenU[1] !== 0x123456789abcdef0n) throw new Error("seenU mismatch");
if (unpackU64(su, 0) !== 0x123456789abcdef0n || unpackU64(su, 3) !== 0n) throw new Error("su writeback");

const su2 = packFlat(U64_EDGES);
ext_roundtrip_u64(su2, 1);
if (seenU[3] !== 0xffffffffffffffffn) throw new Error("seenU u64::MAX");
if (unpackU64(su2, 1) !== (0xffffffffffffffffn ^ 0x123456789abcdef0n)) throw new Error("su2 u64::MAX");

const si = packFlat(I64_EDGES);
ext_roundtrip_i64(si, 2);
if (seenI[0] !== 0n || seenI[1] !== -0x8000000000000000n) throw new Error("seenI i64::MIN");
if (unpackI64(si, 0) !== -1n || unpackI64(si, 2) !== 0x7fffffffffffffffn) throw new Error("si writeback");

const si2 = packFlat(I64_EDGES);
ext_roundtrip_i64(si2, 1);
if (seenI[3] !== -1n || unpackI64(si2, 1) !== 0n) throw new Error("si2 -1");

// Direct place.rs FlatI64Elem read/write across every edge value.
for (let k = 0; k < 4; k++) {{
  const uArr = packFlat(U64_EDGES);
  const iArr = packFlat(I64_EDGES);
  const nextU = U64_EDGES[(k + 1) % 4];
  const nextI = I64_EDGES[(k + 1) % 4];
  const [gotU, gotI] = place_rw(uArr, iArr, k, nextU, nextI);
  if (gotU !== U64_EDGES[2]) throw new Error(`place u64 read mismatch: ${{gotU}}`);
  if (gotI !== I64_EDGES[k]) throw new Error(`place i64 read k=${{k}}: got=${{gotI}} exp=${{I64_EDGES[k]}}`);
  if (unpackU64(uArr, 2) !== nextU) throw new Error(`place u64 write mismatch`);
  if (unpackI64(iArr, k) !== nextI) throw new Error(`place i64 write k=${{k}}`);
}}
"#
        );
        run_node("flat_i64_array_bigint_fallback_and_place_rw", &script);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end MIR fixture verifying from_fn slice_get_unchecked + Guard forget scalarization in Node"
    )]
    #[test]
    fn pair_array_from_fn_slice_get_unchecked_scalarizes_with_zero_bigints() {
        const MAYBE_UNINIT_U64: TypeId = TypeId(740);
        const ARR_MU_4: TypeId = TypeId(741);
        const MUT_ARR_MU_4: TypeId = TypeId(742);
        const SLICE_MU_U64: TypeId = TypeId(743);
        const RAW_MUT_SLICE_MU: TypeId = TypeId(744);
        const RAW_MUT_MU_U64: TypeId = TypeId(745);
        const GUARD_TY: TypeId = TypeId(746);
        const BOOL: TypeId = TypeId(747);
        const UNIT_TY: TypeId = TypeId(748);

        let mut interns = test_interns();
        let sym_mu = interns.intern_str("MaybeUninit");
        let sym_val = interns.intern_str("value");
        let sym_guard = interns.intern_str("Guard");
        let sym_arr_mut = interns.intern_str("array_mut");
        let sym_init = interns.intern_str("initialized");
        let sym_sgu = interns.intern_str("slice_get_unchecked");
        let sym_wvm = interns.intern_str("write_via_move");
        let sym_forget = interns.intern_str("forget");

        interns.intern_type(base_desc(BOOL, TypeKind::Bool, 1));
        let mut unit_d = base_desc(UNIT_TY, TypeKind::Tuple(Vec::new()), 0);
        unit_d.layout = LayoutFacts::zst();
        interns.intern_type(unit_d);

        // `MaybeUninit<u64>`: transparent union over `u64` (8 bytes).
        let mut mu_d = base_desc(
            MAYBE_UNINIT_U64,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 740,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Union {
                    name: sym_mu,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(sym_val),
                        ty: U64,
                        offset: 0,
                    }]),
                    opaque: false,
                },
            },
            8,
        );
        mu_d.js.crosses_transparent_union = true;
        mu_d.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: U64,
        });
        mu_d.js.peeled = U64;
        mu_d.js.shape =
            mires_object::jir::types::JsShape::Int(mires_object::jir::types::IntFacts {
                signed: false,
                width: mires_object::jir::types::IntWidth::W64,
            });
        interns.intern_type(mu_d);

        interns.intern_type(array_desc(ARR_MU_4, MAYBE_UNINIT_U64, 4));
        interns.intern_type(ref_desc(MUT_ARR_MU_4, ARR_MU_4, true, PointerForm::Thin));
        let mut sl_mu = base_desc(SLICE_MU_U64, TypeKind::Slice(MAYBE_UNINIT_U64), 8);
        sl_mu.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(8).unwrap());
        sl_mu.js.is_indirect = true;
        interns.intern_type(sl_mu);
        let mut raw_sl_mu = base_desc(
            RAW_MUT_SLICE_MU,
            TypeKind::RawPointer {
                pointee: SLICE_MU_U64,
                mutable: true,
            },
            8,
        );
        raw_sl_mu.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(raw_sl_mu);
        let mut raw_mu_elem = base_desc(
            RAW_MUT_MU_U64,
            TypeKind::RawPointer {
                pointee: MAYBE_UNINIT_U64,
                mutable: true,
            },
            4,
        );
        raw_mu_elem.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(raw_mu_elem);

        let g_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(sym_arr_mut),
                ty: RAW_MUT_SLICE_MU,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(sym_init),
                ty: USIZE,
                offset: 8,
            },
        ];
        let mut g_d = base_desc(
            GUARD_TY,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 746,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: sym_guard,
                    fields: mires_object::index_vec::IndexVec::from(g_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            12,
        );
        g_d.js.is_indirect = true;
        g_d.js.needs_clone = true;
        interns.intern_type(g_d);

        // Function: fills `[MaybeUninit<u64>; 4]` with `(seed + i * 0x100000001)` using
        // `slice_get_unchecked` + `write_via_move` and forgets a `Guard { array_mut, initialized }`,
        // then reads `arr[idx]` dynamically and returns `arr[0] ^ arr[idx]`.
        let mut b = FuncBuilder::new(item(749), sig(vec![U64, USIZE], U64));
        let entry = FuncBuilder::ENTRY;
        let loop_hdr = b.block();
        let loop_body = b.block();
        let exit = b.block();

        let seed = b.param(U64, NO_ORIGIN);
        let read_idx = b.param(USIZE, NO_ORIGIN);
        let buf = b.cell(ARR_MU_4, false, NO_ORIGIN);
        b.effect(entry, OpKind::CellAlloc(buf), NO_ORIGIN);
        let buf_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Cell(buf),
                path: Vec::new(),
                mutable: true,
            },
            MUT_ARR_MU_4,
            NO_ORIGIN,
        );
        let slice_ptr = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: buf_ref,
                from: MUT_ARR_MU_4,
                to: RAW_MUT_SLICE_MU,
            },
            RAW_MUT_SLICE_MU,
            NO_ORIGIN,
        );
        let zero = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let guard = b.op(
            entry,
            OpKind::Aggregate {
                ty: GUARD_TY,
                variant: 0,
                active_field: None,
                fields: vec![slice_ptr, zero],
            },
            GUARD_TY,
            NO_ORIGIN,
        );
        b.terminate(
            entry,
            RTerm::Goto(mires_jir_ssa::repr::BlockTarget::new(loop_hdr, vec![zero])),
        );

        let i = b.block_param(loop_hdr, USIZE, NO_ORIGIN);
        let four = b.op(
            loop_hdr,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let cond = b.op(
            loop_hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: four,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            loop_hdr,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![mires_jir_ssa::repr::SwitchCase::bare(1, loop_body)],
                default: mires_jir_ssa::repr::BlockTarget::bare(exit),
            },
        );

        let elem_ptr = b.op(
            loop_body,
            OpKind::Intrinsic {
                name: sym_sgu,
                types: vec![MAYBE_UNINIT_U64],
                fallback: None,
                args: vec![slice_ptr, i],
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            RAW_MUT_MU_U64,
            NO_ORIGIN,
        );
        let i_u64 = b.op(
            loop_body,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: i,
                from: USIZE,
                to: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let step_c = b.op(
            loop_body,
            OpKind::Const(ConstTree::Scalar {
                bits: 0x0000_0001_0000_0001,
                width: mires_object::jir::types::IntWidth::W64,
            }),
            U64,
            NO_ORIGIN,
        );
        let delta = b.op(
            loop_body,
            OpKind::Binary {
                op: BinaryOp::Mul,
                l: i_u64,
                r: step_c,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let val = b.op(
            loop_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: seed,
                r: delta,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let _w = b.op(
            loop_body,
            OpKind::Intrinsic {
                name: sym_wvm,
                types: vec![MAYBE_UNINIT_U64],
                fallback: None,
                args: vec![elem_ptr, val],
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            UNIT_TY,
            NO_ORIGIN,
        );
        let one = b.op(
            loop_body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let next_i = b.op(
            loop_body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(
            loop_body,
            RTerm::Goto(mires_jir_ssa::repr::BlockTarget::new(
                loop_hdr,
                vec![next_i],
            )),
        );

        let _fg = b.op(
            exit,
            OpKind::Intrinsic {
                name: sym_forget,
                types: vec![GUARD_TY],
                fallback: None,
                args: vec![guard],
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            UNIT_TY,
            NO_ORIGIN,
        );
        let p0 = b.op(
            exit,
            OpKind::BorrowView {
                root: Root::Cell(buf),
                path: vec![
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 4,
                        from_end: false,
                    },
                    Proj::Field { field: 0, ty: U64 },
                ],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let v0 = b.op(exit, OpKind::Deref(p0), U64, NO_ORIGIN);
        let pk = b.op(
            exit,
            OpKind::BorrowView {
                root: Root::Cell(buf),
                path: vec![Proj::Index(read_idx), Proj::Field { field: 0, ty: U64 }],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let vk = b.op(exit, OpKind::Deref(pk), U64, NO_ORIGIN);
        let out = b.op(
            exit,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: v0,
                r: vk,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b.terminate(exit, RTerm::Return(Some(out)));

        let func = b.finish();
        let js = lower_fn("from_fn_u64_arr", &func, &interns, Profile::ReleaseSpeed);
        assert!(
            js.contains("new Int32Array(4)"),
            "expected paired Int32Array(4) scalarization:\n{js}"
        );
        assert!(
            !js.contains("array_mut") && !js.contains("initialized"),
            "dead Guard wrapper must be completely eliminated:\n{js}"
        );
        // Only boundary unpack of parameter `seed` and final return repack may touch BigInt;
        // zero BigInt array elements or `new Array` allocations inside the loop.
        assert!(
            !js.contains("new Array"),
            "scalarized [MaybeUninit<u64>; 4] must not allocate a JS Array:\n{js}"
        );

        let script = format!(
            r#"{js}
const seeds = [0n, 1n, 0xffffffffn, 0x8000000000000000n, 0xdeadbeefcafebaben, 0xffffffffffffffffn];
for (const s of seeds) {{
  for (let k = 0; k < 4; k++) {{
    const v0 = BigInt.asUintN(64, s);
    const vk = BigInt.asUintN(64, s + BigInt(k) * 0x0000000100000001n);
    const exp = v0 ^ vk;
    const got = from_fn_u64_arr(s, k);
    if (got !== exp) throw new Error(`mismatch seed=${{s}} k=${{k}} got=${{got}} exp=${{exp}}`);
  }}
}}"#
        );
        run_node(
            "pair_array_from_fn_slice_get_unchecked_scalarizes_with_zero_bigints",
            &script,
        );
    }

    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end MIR fixture verifying FlatI64Array local read-only slice::Iter lowering in Node"
    )]
    #[test]
    fn flat_i64_array_readonly_slice_iter_lowers_bigint_free_in_node() {
        const RAW_SLICE_U64: TypeId = TypeId(750);
        const RAW_U64: TypeId = TypeId(751);
        const NONNULL_U64: TypeId = TypeId(752);
        const BOOL: TypeId = TypeId(753);

        let (mut interns, flat_plan) = flat_i64_test_fixture();
        let nn_name = interns.intern_str("NonNull");
        let ptr_field = interns.intern_str("pointer");
        interns.intern_type(base_desc(BOOL, TypeKind::Bool, 1));
        let mut raw_sl = base_desc(
            RAW_SLICE_U64,
            TypeKind::RawPointer {
                pointee: FLAT_SLICE_U64,
                mutable: false,
            },
            8,
        );
        raw_sl.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(raw_sl);
        let mut raw_u64 = base_desc(
            RAW_U64,
            TypeKind::RawPointer {
                pointee: U64,
                mutable: false,
            },
            4,
        );
        raw_u64.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(raw_u64);
        let nn_fields = vec![FieldDescriptor {
            key: FieldKey::Name(ptr_field),
            ty: RAW_U64,
            offset: 0,
        }];
        let mut nn_d = base_desc(
            NONNULL_U64,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 752,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: nn_name,
                    fields: mires_object::index_vec::IndexVec::from(nn_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            4,
        );
        nn_d.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: RAW_U64,
        });
        nn_d.js.peeled = RAW_U64;
        interns.intern_type(nn_d);

        // `sum_state_iter(state: &mut FlatStateBox) -> u64`:
        // Projects `&state.state`, coerces `&[u64; 8] -> &[u64]`, takes `PtrMetadata`,
        // `RawView([Deref])` -> `Cast(PtrToPtr -> *const u64)` -> `NonNull<u64>`,
        // loops `pos in 0..len` reading `&*ptr.add(pos)` and accumulating `acc = acc.wrapping_add(word)`.
        let mut b = FuncBuilder::new(item(755), sig(vec![FLAT_MUT_STATE_BOX], U64));
        let entry = FuncBuilder::ENTRY;
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();

        let state_box = b.param(FLAT_MUT_STATE_BOX, NO_ORIGIN);
        let state_ref = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(state_box),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: FLAT_ARR_U64_8,
                    },
                ],
                mutable: false,
            },
            FLAT_REF_ARR8,
            NO_ORIGIN,
        );
        let slice_ref = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: state_ref,
                from: FLAT_REF_ARR8,
                to: FLAT_REF_SLICE_U64,
            },
            FLAT_REF_SLICE_U64,
            NO_ORIGIN,
        );
        let end_len = b.op(
            entry,
            OpKind::Unary {
                op: mires_object::jir::semantic::UnaryOp::PtrMetadata,
                v: slice_ref,
                ty: FLAT_REF_SLICE_U64,
            },
            USIZE,
            NO_ORIGIN,
        );
        let raw_slice = b.op(
            entry,
            OpKind::RawView {
                root: Root::Value(slice_ref),
                path: vec![Proj::Deref],
                mutable: false,
            },
            RAW_SLICE_U64,
            NO_ORIGIN,
        );
        let base_ptr = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_slice,
                from: RAW_SLICE_U64,
                to: RAW_U64,
            },
            RAW_U64,
            NO_ORIGIN,
        );
        let nn = b.op(
            entry,
            OpKind::Aggregate {
                ty: NONNULL_U64,
                variant: 0,
                active_field: None,
                fields: vec![base_ptr],
            },
            NONNULL_U64,
            NO_ORIGIN,
        );
        let zero_u = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let zero_64 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W64,
            }),
            U64,
            NO_ORIGIN,
        );
        b.terminate(
            entry,
            RTerm::Goto(mires_jir_ssa::repr::BlockTarget::new(
                hdr,
                vec![zero_u, zero_64],
            )),
        );

        let pos = b.block_param(hdr, USIZE, NO_ORIGIN);
        let acc = b.block_param(hdr, U64, NO_ORIGIN);
        let cond = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: pos,
                r: end_len,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![mires_jir_ssa::repr::SwitchCase::bare(1, body)],
                default: mires_jir_ssa::repr::BlockTarget::bare(exit),
            },
        );

        let raw_p = b.op(
            body,
            OpKind::Field {
                base: nn,
                variant: None,
                field: 0,
            },
            RAW_U64,
            NO_ORIGIN,
        );
        let elem_raw = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: raw_p,
                r: pos,
                ty: RAW_U64,
            },
            RAW_U64,
            NO_ORIGIN,
        );
        let elem_ref = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Value(elem_raw),
                path: vec![Proj::Deref],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        let word = b.op(body, OpKind::Deref(elem_ref), U64, NO_ORIGIN);
        let next_acc = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: acc,
                r: word,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let next_pos = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: pos,
                r: one,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(
            body,
            RTerm::Goto(mires_jir_ssa::repr::BlockTarget::new(
                hdr,
                vec![next_pos, next_acc],
            )),
        );

        b.terminate(exit, RTerm::Return(Some(acc)));

        let lowered = lower_func_e2e_with_flat("sum_state_iter", b.finish(), &interns, &flat_plan);
        let lowered_js = jsast::stmt_to_string(&lowered.item.decl);
        assert!(
            !lowered_js.contains("BigInt.asIntN") && !lowered_js.contains(">> 32n"),
            "FlatI64Array read-only slice::Iter must never unpack BigInt:\n{lowered_js}"
        );
        assert!(
            !lowered_js.contains("$b:") && !lowered_js.contains("$l:"),
            "FlatI64Array read-only slice::Iter must not allocate slice/slot records:\n{lowered_js}"
        );
        assert!(
            lowered_js.contains("<< 1"),
            "expected interleaved Int32Array(2*N) indexing:\n{lowered_js}"
        );

        let script = format!(
            r#"{lowered_js}
function packFlat(arr) {{
  const out = new Int32Array(arr.length * 2);
  for (let i = 0; i < arr.length; i++) {{
    out[2 * i] = Number(BigInt.asIntN(32, arr[i]));
    out[2 * i + 1] = Number(BigInt.asIntN(32, arr[i] >> 32n));
  }}
  return out;
}}
const words = [
  0x6a09e667f3bcc908n, 0xbb67ae8584caa73bn, 0x3c6ef372fe94f82bn, 0xa54ff53a5f1d36f1n,
  0x510e527fade682d1n, 0x9b05688c2b3e6c1fn, 0x1f83d9abfb41bd6bn, 0x5be0cd19137e2179n,
];
const expected = BigInt.asUintN(64, words.reduce((a, b) => a + b, 0n));
const got = sum_state_iter({{ state: packFlat(words) }});
if (got !== expected) throw new Error(`mismatch got=${{got.toString(16)}} exp=${{expected.toString(16)}}`);
"#
        );
        run_node(
            "flat_i64_array_readonly_slice_iter_lowers_bigint_free_in_node",
            &script,
        );
    }

    #[test]
    fn placeholder_u64_borrow_view_never_emits_bigint_unpack() {
        const U32: TypeId = TypeId(760);
        let (mut interns, flat_plan) = flat_i64_test_fixture();
        interns.intern_type(int_desc(U32, false, 32, IntRepr::Number));
        let sym_rotr = interns.intern_str("rotate_right");

        // Function has NO direct `[u64; 8]` or `&[u64; 8]` locals/cells — only `&mut FlatStateBox`
        // + multi-step `BorrowView(state, [Deref, Field(state), Index(idx)]) -> &mut u64`.
        // Also tests that a 3-rotate SHA-512 sigma1-style expression stays nested without
        // excessive `$t` statement blowup!
        let mut b = FuncBuilder::new(item(761), sig(vec![FLAT_MUT_STATE_BOX, USIZE], UNIT));
        let entry = FuncBuilder::ENTRY;
        let state_box = b.param(FLAT_MUT_STATE_BOX, NO_ORIGIN);
        let idx = b.param(USIZE, NO_ORIGIN);

        let elem_ptr = b.op(
            entry,
            OpKind::BorrowView {
                root: Root::Value(state_box),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: FLAT_ARR_U64_8,
                    },
                    Proj::Index(idx),
                ],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        let x = b.op(entry, OpKind::Deref(elem_ptr), U64, NO_ORIGIN);
        let c14 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 14,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        let c18 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 18,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        let c41 = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 41,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        );
        let r1 = b.op(
            entry,
            OpKind::Intrinsic {
                name: sym_rotr,
                types: vec![U64],
                fallback: None,
                args: vec![x, c14],
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            U64,
            NO_ORIGIN,
        );
        let r2 = b.op(
            entry,
            OpKind::Intrinsic {
                name: sym_rotr,
                types: vec![U64],
                fallback: None,
                args: vec![x, c18],
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            U64,
            NO_ORIGIN,
        );
        let r3 = b.op(
            entry,
            OpKind::Intrinsic {
                name: sym_rotr,
                types: vec![U64],
                fallback: None,
                args: vec![x, c41],
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            U64,
            NO_ORIGIN,
        );
        let x12 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: r1,
                r: r2,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let sigma1 = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: x12,
                r: r3,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::StoreThrough {
                ptr: elem_ptr,
                v: sigma1,
            },
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(None));

        let lowered =
            lower_func_e2e_with_flat("sigma1_state_slot", b.finish(), &interns, &flat_plan);
        let lowered_js = jsast::stmt_to_string(&lowered.item.decl);
        assert!(
            !lowered_js.contains("BigInt") && !lowered_js.contains(">> 32n"),
            "PlacePrefix BorrowView on FlatI64Array field must emit zero BigInt:\n{lowered_js}"
        );
        // Verify raised inline-lane threshold keeps single-rotate lanes nested (not blown up
        // into extra `$t` temp bindings for a single sigma1).
        let temp_assigns = lowered_js
            .lines()
            .filter(|line| {
                let t = line.trim_start();
                t.starts_with("$t") && !t.contains('[') && t.contains(" = ")
            })
            .count();
        assert!(
            temp_assigns <= 4,
            "inline rotate+XOR lanes should stay compact (got {temp_assigns} $t assigns):\n{lowered_js}"
        );

        let script = format!(
            r#"{lowered_js}
function packFlat(arr) {{
  const out = new Int32Array(arr.length * 2);
  for (let i = 0; i < arr.length; i++) {{
    out[2 * i] = Number(BigInt.asIntN(32, arr[i]));
    out[2 * i + 1] = Number(BigInt.asIntN(32, arr[i] >> 32n));
  }}
  return out;
}}
function unpackU64(ta, i) {{
  return (BigInt(ta[2 * i + 1] >>> 0) << 32n) | BigInt(ta[2 * i] >>> 0);
}}
function rotr64(v, n) {{
  const b = BigInt(n);
  return BigInt.asUintN(64, (v >> b) | (v << (64n - b)));
}}
const init = [
  0n, 1n, 0xffffffffffffffffn, 0x8000000000000000n,
  0x6a09e667f3bcc908n, 0xbb67ae8584caa73bn, 0x3c6ef372fe94f82bn, 0xa54ff53a5f1d36f1n,
];
for (let i = 0; i < 8; i++) {{
  const box = {{ state: packFlat(init) }};
  sigma1_state_slot(box, i);
  const x = init[i];
  const exp = rotr64(x, 14) ^ rotr64(x, 18) ^ rotr64(x, 41);
  const got = unpackU64(box.state, i);
  if (got !== exp) throw new Error(`i=${{i}} got=${{got.toString(16)}} exp=${{exp.toString(16)}}`);
}}
"#
        );
        run_node(
            "placeholder_u64_borrow_view_never_emits_bigint_unpack",
            &script,
        );
    }

    const FLAT_MU_U64: TypeId = TypeId(780);
    const FLAT_ARR_MU_16: TypeId = TypeId(781);
    const FLAT_RAW_MUT_MU_U64: TypeId = TypeId(782);
    const FLAT_RAW_CONST_MU_U64: TypeId = TypeId(783);
    const FLAT_TUPLE_TWO_ARR16: TypeId = TypeId(784);
    const FLAT_TUPLE_ARR16_U64: TypeId = TypeId(785);

    fn flat_mu16_fixture() -> (
        Interns,
        crate::plan::flat_i64_array::FlatI64ArrayPlan,
        mires_object::jir::interns::StrId,
        mires_object::jir::interns::StrId,
    ) {
        let (mut interns, flat_plan) = flat_i64_test_fixture();
        let sym_mu = interns.intern_str("MaybeUninit");
        let sym_val = interns.intern_str("value");
        let sym_wvm = interns.intern_str("write_via_move");
        let sym_rvc = interns.intern_str("read_via_copy");

        let mut mu_d = base_desc(
            FLAT_MU_U64,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 780,
                },
                args: Vec::new(),
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Union {
                    name: sym_mu,
                    fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(sym_val),
                        ty: U64,
                        offset: 0,
                    }]),
                    opaque: false,
                },
            },
            8,
        );
        mu_d.js.crosses_transparent_union = true;
        mu_d.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: U64,
        });
        mu_d.js.peeled = U64;
        mu_d.js.shape =
            mires_object::jir::types::JsShape::Int(mires_object::jir::types::IntFacts {
                signed: false,
                width: mires_object::jir::types::IntWidth::W64,
            });
        interns.intern_type(mu_d);

        interns.intern_type(array_desc(FLAT_ARR_MU_16, FLAT_MU_U64, 16));
        let mut raw_mut = base_desc(
            FLAT_RAW_MUT_MU_U64,
            TypeKind::RawPointer {
                pointee: FLAT_MU_U64,
                mutable: true,
            },
            4,
        );
        raw_mut.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(raw_mut);
        let mut raw_const = base_desc(
            FLAT_RAW_CONST_MU_U64,
            TypeKind::RawPointer {
                pointee: FLAT_MU_U64,
                mutable: false,
            },
            4,
        );
        raw_const.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(raw_const);

        let mut tup2 = base_desc(
            FLAT_TUPLE_TWO_ARR16,
            TypeKind::Tuple(vec![ARR_U64_16, ARR_U64_16]),
            256,
        );
        tup2.js.is_indirect = true;
        tup2.js.needs_clone = true;
        tup2.js.shape = mires_object::jir::types::JsShape::PositionalFields(
            mires_object::index_vec::IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: ARR_U64_16,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: ARR_U64_16,
                    offset: 128,
                },
            ]),
        );
        interns.intern_type(tup2);

        let mut tup_arr_u64 = base_desc(
            FLAT_TUPLE_ARR16_U64,
            TypeKind::Tuple(vec![ARR_U64_16, U64]),
            136,
        );
        tup_arr_u64.js.is_indirect = true;
        tup_arr_u64.js.needs_clone = true;
        tup_arr_u64.js.shape = mires_object::jir::types::JsShape::PositionalFields(
            mires_object::index_vec::IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: ARR_U64_16,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: U64,
                    offset: 128,
                },
            ]),
        );
        interns.intern_type(tup_arr_u64);

        (interns, flat_plan, sym_wvm, sym_rvc)
    }

    fn read_flat8_elem(b: &mut FuncBuilder, bb: RBlockId, seeds: ValueId, offset: u64) -> ValueId {
        let p = b.op(
            bb,
            OpKind::BorrowView {
                root: Root::Value(seeds),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset,
                        min_length: 8,
                        from_end: false,
                    },
                ],
                mutable: false,
            },
            REF_U64,
            NO_ORIGIN,
        );
        b.op(bb, OpKind::Deref(p), U64, NO_ORIGIN)
    }

    fn build_two_iter_from_fn_loop_ir(
        item_hash: u64,
        sym_wvm: mires_object::jir::interns::StrId,
        hoisted_alloc: bool,
    ) -> Func {
        let mut b = FuncBuilder::new(
            item(item_hash),
            sig(vec![FLAT_REF_ARR8, USIZE, ARR_U64_16], FLAT_TUPLE_TWO_ARR16),
        );
        let entry = FuncBuilder::ENTRY;
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();

        let seeds = b.param(FLAT_REF_ARR8, NO_ORIGIN);
        let dyn_idx = b.param(USIZE, NO_ORIGIN);
        let dummy = b.param(ARR_U64_16, NO_ORIGIN);
        let buf = b.cell(FLAT_ARR_MU_16, false, NO_ORIGIN);
        let s0 = read_flat8_elem(&mut b, entry, seeds, 0);
        let s1 = read_flat8_elem(&mut b, entry, seeds, 1);

        if hoisted_alloc {
            b.effect(entry, OpKind::CellAlloc(buf), NO_ORIGIN);
            let init_u = b.op(
                entry,
                OpKind::Const(ConstTree::Unit),
                FLAT_ARR_MU_16,
                NO_ORIGIN,
            );
            b.effect(
                entry,
                OpKind::CellStore {
                    cell: buf,
                    v: init_u,
                },
                NO_ORIGIN,
            );
        }
        let zero_u = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(
            entry,
            RTerm::Goto(mires_jir_ssa::repr::BlockTarget::new(
                hdr,
                vec![zero_u, dummy, dummy],
            )),
        );

        let iter = b.block_param(hdr, USIZE, NO_ORIGIN);
        let prev = b.block_param(hdr, ARR_U64_16, NO_ORIGIN);
        let curr = b.block_param(hdr, ARR_U64_16, NO_ORIGIN);
        let two = b.op(
            hdr,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let cond = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: iter,
                r: two,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![mires_jir_ssa::repr::SwitchCase::bare(1, body)],
                default: mires_jir_ssa::repr::BlockTarget::bare(exit),
            },
        );

        if !hoisted_alloc {
            b.effect(body, OpKind::CellAlloc(buf), NO_ORIGIN);
            let init_u = b.op(
                body,
                OpKind::Const(ConstTree::Unit),
                FLAT_ARR_MU_16,
                NO_ORIGIN,
            );
            b.effect(
                body,
                OpKind::CellStore {
                    cell: buf,
                    v: init_u,
                },
                NO_ORIGIN,
            );
        }
        let iter_u64 = b.op(
            body,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: iter,
                from: USIZE,
                to: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let off = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Mul,
                l: iter_u64,
                r: s1,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let cur_seed = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: s0,
                r: off,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let ep_dyn = b.op(
            body,
            OpKind::RawView {
                root: Root::Cell(buf),
                path: vec![Proj::Index(dyn_idx)],
                mutable: true,
            },
            FLAT_RAW_MUT_MU_U64,
            NO_ORIGIN,
        );
        b.effect(
            body,
            OpKind::Intrinsic {
                name: sym_wvm,
                types: vec![FLAT_MU_U64],
                fallback: None,
                args: vec![ep_dyn, cur_seed],
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            NO_ORIGIN,
        );
        let mask = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 0x55aa_55aa_1234_5678,
                width: mires_object::jir::types::IntWidth::W64,
            }),
            U64,
            NO_ORIGIN,
        );
        let head_val = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: cur_seed,
                r: mask,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let ep0 = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Cell(buf),
                path: vec![
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 16,
                        from_end: false,
                    },
                    Proj::Field { field: 0, ty: U64 },
                ],
                mutable: true,
            },
            MUT_U64,
            NO_ORIGIN,
        );
        b.effect(
            body,
            OpKind::StoreThrough {
                ptr: ep0,
                v: head_val,
            },
            NO_ORIGIN,
        );
        let loaded = b.op(body, OpKind::CellLoad(buf), FLAT_ARR_MU_16, NO_ORIGIN);
        let pv = b.op(
            body,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: loaded,
                from: FLAT_ARR_MU_16,
                to: ARR_U64_16,
            },
            ARR_U64_16,
            NO_ORIGIN,
        );
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let next_iter = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: iter,
                r: one,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(
            body,
            RTerm::Goto(mires_jir_ssa::repr::BlockTarget::new(
                hdr,
                vec![next_iter, curr, pv],
            )),
        );

        let tup = b.op(
            exit,
            OpKind::Aggregate {
                ty: FLAT_TUPLE_TWO_ARR16,
                variant: 0,
                active_field: None,
                fields: vec![prev, curr],
            },
            FLAT_TUPLE_TWO_ARR16,
            NO_ORIGIN,
        );
        b.terminate(exit, RTerm::Return(Some(tup)));
        b.finish()
    }

    fn build_straight_from_fn_u64_16_ir(sym_wvm: mires_object::jir::interns::StrId) -> Func {
        let mut b = FuncBuilder::new(item(786), sig(vec![FLAT_REF_ARR8], ARR_U64_16));
        let entry = FuncBuilder::ENTRY;
        let hdr = b.block();
        let body = b.block();
        let exit = b.block();

        let seeds = b.param(FLAT_REF_ARR8, NO_ORIGIN);
        let seed = read_flat8_elem(&mut b, entry, seeds, 0);
        let buf = b.cell(FLAT_ARR_MU_16, false, NO_ORIGIN);
        b.effect(entry, OpKind::CellAlloc(buf), NO_ORIGIN);
        let init_u = b.op(
            entry,
            OpKind::Const(ConstTree::Unit),
            FLAT_ARR_MU_16,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::CellStore {
                cell: buf,
                v: init_u,
            },
            NO_ORIGIN,
        );
        let zero_u = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(
            entry,
            RTerm::Goto(mires_jir_ssa::repr::BlockTarget::new(hdr, vec![zero_u])),
        );

        let i = b.block_param(hdr, USIZE, NO_ORIGIN);
        let sixteen = b.op(
            hdr,
            OpKind::Const(ConstTree::Scalar {
                bits: 16,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let cond = b.op(
            hdr,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: sixteen,
                ty: USIZE,
            },
            BOOL,
            NO_ORIGIN,
        );
        b.terminate(
            hdr,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL,
                cases: vec![mires_jir_ssa::repr::SwitchCase::bare(1, body)],
                default: mires_jir_ssa::repr::BlockTarget::bare(exit),
            },
        );

        let ep = b.op(
            body,
            OpKind::RawView {
                root: Root::Cell(buf),
                path: vec![Proj::Index(i)],
                mutable: true,
            },
            FLAT_RAW_MUT_MU_U64,
            NO_ORIGIN,
        );
        let i_u64 = b.op(
            body,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: i,
                from: USIZE,
                to: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let stride = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 0x0000_0001_0000_0001,
                width: mires_object::jir::types::IntWidth::W64,
            }),
            U64,
            NO_ORIGIN,
        );
        let mul = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Mul,
                l: i_u64,
                r: stride,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let val = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: seed,
                r: mul,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b.effect(
            body,
            OpKind::Intrinsic {
                name: sym_wvm,
                types: vec![FLAT_MU_U64],
                fallback: None,
                args: vec![ep, val],
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            NO_ORIGIN,
        );
        let one = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: mires_object::jir::types::IntWidth::W32,
            }),
            USIZE,
            NO_ORIGIN,
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: one,
                ty: USIZE,
            },
            USIZE,
            NO_ORIGIN,
        );
        b.terminate(
            body,
            RTerm::Goto(mires_jir_ssa::repr::BlockTarget::new(hdr, vec![next_i])),
        );

        let loaded = b.op(exit, OpKind::CellLoad(buf), FLAT_ARR_MU_16, NO_ORIGIN);
        let pv = b.op(
            exit,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: loaded,
                from: FLAT_ARR_MU_16,
                to: ARR_U64_16,
            },
            ARR_U64_16,
            NO_ORIGIN,
        );
        b.terminate(exit, RTerm::Return(Some(pv)));
        b.finish()
    }

    #[test]
    fn interleaved_pair_array_from_fn_zero_copy_move_straight_and_loop() {
        let (interns, flat_plan, sym_wvm, _sym_rvc) = flat_mu16_fixture();

        // (a1) Straight-line `from_fn`: `Cell<[MaybeUninit<u64>; 16]>` filled in a dynamic loop,
        // then `CellLoad` + `Transmute` to committed `FlatI64Array([u64; 16])`.
        let straight = lower_func_e2e_with_flat(
            "from_fn_u64_16",
            build_straight_from_fn_u64_16_ir(sym_wvm),
            &interns,
            &flat_plan,
        );
        let straight_js = jsast::stmt_to_string(&straight.item.decl);
        assert_eq!(
            straight_js.matches("new Int32Array(32)").count(),
            1,
            "straight-line from_fn must allocate exactly one Int32Array(32):\n{straight_js}"
        );
        assert!(
            !straight_js.contains("Int32Array(16)") && !straight_js.contains(".slice("),
            "straight-line from_fn must have zero Int32Array(16) and zero .slice():\n{straight_js}"
        );
        assert!(
            !straight_js.contains("BigInt") && !straight_js.contains(">> 32n"),
            "straight-line from_fn must be BigInt-free:\n{straight_js}"
        );

        // (a2) Loop where `CellAlloc` + `CellStore` re-allocates a fresh buffer each iteration.
        let loop_func = build_two_iter_from_fn_loop_ir(787, sym_wvm, false);
        let looped =
            lower_func_e2e_with_flat("from_fn_loop_realloc", loop_func, &interns, &flat_plan);
        let looped_js = jsast::stmt_to_string(&looped.item.decl);
        assert_eq!(
            looped_js.matches("new Int32Array(32)").count(),
            1,
            "per-iteration CellAlloc loop must allocate exactly one Int32Array(32):\n{looped_js}"
        );
        assert!(
            !looped_js.contains("Int32Array(16)") && !looped_js.contains(".slice("),
            "per-iteration CellAlloc loop must move zero-copy without .slice():\n{looped_js}"
        );
        assert!(
            !looped_js.contains("BigInt") && !looped_js.contains(">> 32n"),
            "per-iteration CellAlloc loop must be BigInt-free:\n{looped_js}"
        );

        let script = format!(
            r#"{straight_js}
{looped_js}
function packFlat8(arr) {{
  const out = new Int32Array(16);
  for (let i = 0; i < arr.length; i++) {{
    out[2 * i] = Number(BigInt.asIntN(32, arr[i]));
    out[2 * i + 1] = Number(BigInt.asIntN(32, arr[i] >> 32n));
  }}
  return out;
}}
function unpackU64(ta, i) {{
  return (BigInt(ta[2 * i + 1] >>> 0) << 32n) | BigInt(ta[2 * i] >>> 0);
}}
for (const seed of [0n, 0x123456789abcdef0n, 0xffffffffffffffffn]) {{
  const out = from_fn_u64_16(packFlat8([seed]));
  if (!(out instanceof Int32Array) || out.length !== 32) throw new Error("bad type/len");
  for (let i = 0; i < 16; i++) {{
    const exp = BigInt.asUintN(64, seed + BigInt(i) * 0x0000000100000001n);
    const got = unpackU64(out, i);
    if (got !== exp) throw new Error(`straight i=${{i}} got=${{got.toString(16)}} exp=${{exp.toString(16)}}`);
  }}
}}
const s0 = 0x1122334455667788n;
const s1 = 0x0102030405060708n;
const [a0, a1] = from_fn_loop_realloc(packFlat8([s0, s1]), 7, new Int32Array(32));
if (a0 === a1) throw new Error("per-iteration CellAlloc must return distinct Int32Array buffers");
const mask = 0x55aa55aa12345678n;
const exp0 = s0;
const exp1 = BigInt.asUintN(64, s0 + s1);
if (unpackU64(a0, 7) !== exp0 || unpackU64(a0, 0) !== (exp0 ^ mask)) throw new Error("a0 mismatch");
if (unpackU64(a1, 7) !== exp1 || unpackU64(a1, 0) !== (exp1 ^ mask)) throw new Error("a1 mismatch");
a0[14] ^= 12345;
if (unpackU64(a1, 7) !== exp1) throw new Error("mutating a0 must not affect a1");
"#
        );
        run_node(
            "interleaved_pair_array_from_fn_zero_copy_move_straight_and_loop",
            &script,
        );
    }

    #[test]
    fn interleaved_pair_array_falls_back_to_slice_when_root_live_after_transmute_or_hoisted() {
        let (interns, flat_plan, sym_wvm, sym_rvc) = flat_mu16_fixture();

        // (b1) `root` is written and read AFTER `Transmute` -> MUST fall back to `.slice()`
        // eagerly at `Transmute`'s def site, preserving isolation even when `pv` is single-use!
        let mut b = FuncBuilder::new(
            item(788),
            sig(vec![FLAT_REF_ARR8, USIZE], FLAT_TUPLE_ARR16_U64),
        );
        let entry = FuncBuilder::ENTRY;
        let seeds = b.param(FLAT_REF_ARR8, NO_ORIGIN);
        let dyn_idx = b.param(USIZE, NO_ORIGIN);
        let seed = read_flat8_elem(&mut b, entry, seeds, 0);
        let buf = b.cell(FLAT_ARR_MU_16, false, NO_ORIGIN);
        b.effect(entry, OpKind::CellAlloc(buf), NO_ORIGIN);
        let init_u = b.op(
            entry,
            OpKind::Const(ConstTree::Unit),
            FLAT_ARR_MU_16,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::CellStore {
                cell: buf,
                v: init_u,
            },
            NO_ORIGIN,
        );
        let ep_w = b.op(
            entry,
            OpKind::RawView {
                root: Root::Cell(buf),
                path: vec![Proj::Index(dyn_idx)],
                mutable: true,
            },
            FLAT_RAW_MUT_MU_U64,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::Intrinsic {
                name: sym_wvm,
                types: vec![FLAT_MU_U64],
                fallback: None,
                args: vec![ep_w, seed],
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            NO_ORIGIN,
        );
        let loaded = b.op(entry, OpKind::CellLoad(buf), FLAT_ARR_MU_16, NO_ORIGIN);
        let pv = b.op(
            entry,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: loaded,
                from: FLAT_ARR_MU_16,
                to: ARR_U64_16,
            },
            ARR_U64_16,
            NO_ORIGIN,
        );
        let xor_c = b.op(
            entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0xdead_beef_cafe_babe,
                width: mires_object::jir::types::IntWidth::W64,
            }),
            U64,
            NO_ORIGIN,
        );
        let mutated = b.op(
            entry,
            OpKind::Binary {
                op: BinaryOp::BitXor,
                l: seed,
                r: xor_c,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b.effect(
            entry,
            OpKind::Intrinsic {
                name: sym_wvm,
                types: vec![FLAT_MU_U64],
                fallback: None,
                args: vec![ep_w, mutated],
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            NO_ORIGIN,
        );
        let ep_r = b.op(
            entry,
            OpKind::RawView {
                root: Root::Cell(buf),
                path: vec![Proj::Index(dyn_idx)],
                mutable: false,
            },
            FLAT_RAW_CONST_MU_U64,
            NO_ORIGIN,
        );
        let after = b.op(
            entry,
            OpKind::Intrinsic {
                name: sym_rvc,
                types: vec![FLAT_MU_U64],
                fallback: None,
                args: vec![ep_r],
                track_caller: mires_object::jir::origin::CallerLocation::None,
            },
            U64,
            NO_ORIGIN,
        );
        let tup = b.op(
            entry,
            OpKind::Aggregate {
                ty: FLAT_TUPLE_ARR16_U64,
                variant: 0,
                active_field: None,
                fields: vec![pv, after],
            },
            FLAT_TUPLE_ARR16_U64,
            NO_ORIGIN,
        );
        b.terminate(entry, RTerm::Return(Some(tup)));

        let live_after =
            lower_func_e2e_with_flat("from_fn_then_mutate", b.finish(), &interns, &flat_plan);
        let live_after_js = jsast::stmt_to_string(&live_after.item.decl);
        assert_eq!(
            live_after_js.matches("new Int32Array(32)").count(),
            1,
            "InterleavedTypedArray fallback must still allocate one Int32Array(32):\n{live_after_js}"
        );
        assert!(
            !live_after_js.contains("Int32Array(16)") && live_after_js.contains(".slice()"),
            "live root after Transmute must use InterleavedTypedArray + .slice():\n{live_after_js}"
        );
        assert!(
            !live_after_js.contains("BigInt.asIntN") && !live_after_js.contains(">> 32n"),
            "read_via_copy/write_via_move on InterleavedTypedArray must avoid BigInt unpack:\n{live_after_js}"
        );

        // (b2) `CellAlloc` hoisted outside a 2-iteration loop containing `Transmute` -> MUST fall
        // back to `.slice()` so iteration 1 does not clobber iteration 0's escaped array!
        let hoisted_func = build_two_iter_from_fn_loop_ir(789, sym_wvm, true);
        let hoisted =
            lower_func_e2e_with_flat("from_fn_loop_hoisted", hoisted_func, &interns, &flat_plan);
        let hoisted_js = jsast::stmt_to_string(&hoisted.item.decl);
        assert!(
            !hoisted_js.contains("Int32Array(16)") && hoisted_js.contains(".slice()"),
            "hoisted CellAlloc outside loop must fall back to .slice():\n{hoisted_js}"
        );
        assert!(
            !hoisted_js.contains("BigInt") && !hoisted_js.contains(">> 32n"),
            "hoisted loop must remain BigInt-free:\n{hoisted_js}"
        );

        let script = format!(
            r#"{live_after_js}
{hoisted_js}
function packFlat8(arr) {{
  const out = new Int32Array(16);
  for (let i = 0; i < arr.length; i++) {{
    out[2 * i] = Number(BigInt.asIntN(32, arr[i]));
    out[2 * i + 1] = Number(BigInt.asIntN(32, arr[i] >> 32n));
  }}
  return out;
}}
function unpackU64(ta, i) {{
  return (BigInt(ta[2 * i + 1] >>> 0) << 32n) | BigInt(ta[2 * i] >>> 0);
}}
const seed = 0xfeedface12345678n;
const xorC = 0xdeadbeefcafebaben;
const [snap, after] = from_fn_then_mutate(packFlat8([seed]), 5);
if (unpackU64(snap, 5) !== seed) {{
  throw new Error(`post-transmute mutation leaked into snap: got=${{unpackU64(snap, 5).toString(16)}}`);
}}
if (after !== (seed ^ xorC)) {{
  throw new Error(`after mismatch: got=${{after.toString(16)}}`);
}}
const s0 = 0x1122334455667788n;
const s1 = 0x0102030405060708n;
const [h0, h1] = from_fn_loop_hoisted(packFlat8([s0, s1]), 9, new Int32Array(32));
if (h0 === h1) throw new Error("hoisted CellAlloc loop must return isolated .slice() buffers");
const mask = 0x55aa55aa12345678n;
const exp0 = s0;
const exp1 = BigInt.asUintN(64, s0 + s1);
if (unpackU64(h0, 9) !== exp0 || unpackU64(h0, 0) !== (exp0 ^ mask)) throw new Error("h0 mismatch");
if (unpackU64(h1, 9) !== exp1 || unpackU64(h1, 0) !== (exp1 ^ mask)) throw new Error("h1 mismatch");
h0[18] ^= 9999;
if (unpackU64(h1, 9) !== exp1) throw new Error("mutating h0 must not affect h1");
"#
        );
        run_node(
            "interleaved_pair_array_falls_back_to_slice_when_root_live_after_transmute_or_hoisted",
            &script,
        );
    }

    #[test]
    fn bigint_cmp_elides_as_int_n_and_preserves_cross_sign_cast_soundness() {
        const U64: TypeId = TypeId(0);
        const I64: TypeId = TypeId(1);
        const BOOL: TypeId = TypeId(2);
        const BOX_STRUCT: TypeId = TypeId(3);

        let mut interns = Interns::default();
        let sym_box = interns.intern_str("GenHolder");
        let sym_gen = interns.intern_str("generation");
        let sym_other = interns.intern_str("other");
        interns.intern_type(int_desc(U64, false, 64, IntRepr::BigInt));
        interns.intern_type(int_desc(I64, true, 64, IntRepr::BigInt));
        interns.intern_type(base_desc(BOOL, TypeKind::Bool, 1));
        let holder_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(sym_gen),
                ty: U64,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(sym_other),
                ty: U64,
                offset: 8,
            },
        ];
        let mut holder_d = base_desc(
            BOX_STRUCT,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 500,
                },
                args: vec![],
                abi: mires_object::jir::types::NominalAbi::Rust,
                boundary: mires_object::jir::types::PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: sym_box,
                    fields: mires_object::index_vec::IndexVec::from(holder_fields),
                    meta: mires_object::jir::types::StructMeta::default(),
                },
            },
            16,
        );
        holder_d.js.is_indirect = true;
        interns.intern_type(holder_d);

        let empty_flat = crate::plan::flat_i64_array::FlatI64ArrayPlan::default();

        // 1. Struct-field `u64 == u64` (like `SyncStorage::try_write`): ZERO `BigInt.asIntN` / `>> 32n`.
        let mut b1 = FuncBuilder::new(item(901), sig(vec![BOX_STRUCT], BOOL));
        let h = b1.param(BOX_STRUCT, NO_ORIGIN);
        let f_gen = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: h,
                variant: None,
                field: 0,
            },
            U64,
            NO_ORIGIN,
        );
        let f_other = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: h,
                variant: None,
                field: 1,
            },
            U64,
            NO_ORIGIN,
        );
        let eq = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: f_gen,
                r: f_other,
                ty: U64,
            },
            BOOL,
            NO_ORIGIN,
        );
        b1.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(eq)));
        let field_eq = lower_func_e2e_with_flat("field_eq", b1.finish(), &interns, &empty_flat);
        let field_eq_js = jsast::stmt_to_string(&field_eq.item.decl);
        assert!(
            !field_eq_js.contains("asIntN") && !field_eq_js.contains("32n"),
            "struct field u64 == u64 must compare BigInts directly without asIntN:\n{field_eq_js}"
        );

        // 2. Non-inline `u64` param compared with `0` and returned: stays `bigint_native` end-to-end.
        let mut b2 = FuncBuilder::new(item(902), sig(vec![U64, U64], U64));
        let p0 = b2.param(U64, NO_ORIGIN);
        let p1 = b2.param(U64, NO_ORIGIN);
        let z0 = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: mires_object::jir::types::IntWidth::W64,
            }),
            U64,
            NO_ORIGIN,
        );
        let is_zero = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: p0,
                r: z0,
                ty: U64,
            },
            BOOL,
            NO_ORIGIN,
        );
        let bb_t = b2.block();
        let bb_f = b2.block();
        b2.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: is_zero,
                scrut_ty: BOOL,
                cases: vec![SwitchCase::new(1, BlockTarget::bare(bb_t))],
                default: BlockTarget::bare(bb_f),
            },
        );
        b2.terminate(bb_t, RTerm::Return(Some(p1)));
        b2.terminate(bb_f, RTerm::Return(Some(p0)));
        let param_nz = lower_func_e2e_with_flat("param_nz", b2.finish(), &interns, &empty_flat);
        let param_nz_js = jsast::stmt_to_string(&param_nz.item.decl);
        assert!(
            !param_nz_js.contains("asIntN") && !param_nz_js.contains("<< 32n"),
            "bigint_native u64 compared with 0 and returned must emit ZERO unpack/repack:\n{param_nz_js}"
        );

        // 3. Cross-signedness soundness: `(x_i64 as u64) == y_u64` with `-1i64` vs `u64::MAX`
        //    MUST evaluate to `true` (must NOT compare `-1n === 18446744073709551615n`).
        let mut b3 = FuncBuilder::new(item(903), sig(vec![I64, U64], BOOL));
        let x_i64 = b3.param(I64, NO_ORIGIN);
        let y_u64 = b3.param(U64, NO_ORIGIN);
        let x_as_u64 = b3.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: x_i64,
                from: I64,
                to: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let cross_eq = b3.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: x_as_u64,
                r: y_u64,
                ty: U64,
            },
            BOOL,
            NO_ORIGIN,
        );
        b3.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cross_eq)));
        let cross_cmp = lower_func_e2e_with_flat("cross_cmp", b3.finish(), &interns, &empty_flat);
        let cross_cmp_js = jsast::stmt_to_string(&cross_cmp.item.decl);

        // 4. `into_bigint` folds constant pairs and already-unpacked BigInts without `<< 32n`.
        let const_packed = jsast::expr_to_string(
            &I64PairExpr::literal(u128::from(0x0123_4567_89ab_cdefu64))
                .into_bigint(false)
                .into_expr(),
        );
        assert!(
            !const_packed.contains("<<"),
            "constant pair into_bigint must fold to literal: {const_packed}"
        );
        let roundtrip_packed = jsast::expr_to_string(
            &BigIntExpr::from_bigint(jsast::id("k"))
                .unpack_to_pair()
                .into_bigint(false)
                .into_expr(),
        );
        assert_eq!(roundtrip_packed, "BigInt.asUintN(64, k)");

        let script = format!(
            r#"{field_eq_js}
{param_nz_js}
{cross_cmp_js}
if (field_eq({{ generation: 0xdeadbeef12345678n, other: 0xdeadbeef12345678n }}) !== true) throw new Error("field_eq true failed");
if (field_eq({{ generation: 0xdeadbeef12345678n, other: 0xdeadbeef12345679n }}) !== false) throw new Error("field_eq false failed");
if (param_nz(0n, 42n) !== 42n) throw new Error("param_nz zero failed");
if (param_nz(99n, 42n) !== 99n) throw new Error("param_nz nonzero failed");
if (cross_cmp(-1n, 18446744073709551615n) !== true) throw new Error("cross_cmp (-1 as u64) == u64::MAX failed");
if (cross_cmp(-1n, 0n) !== false) throw new Error("cross_cmp (-1 as u64) == 0 failed");
"#
        );
        run_node("bigint_cmp_and_cross_sign_soundness", &script);
    }

    #[test]
    fn i64_pair_into_bigint_zero_hi_and_zero_lo_execute_in_node() {
        let u_hi0 = jsast::expr_to_string(
            &I64PairExpr::new(Int32Expr::from_i32(jsast::id("lo")), Int32Expr::lit(0))
                .into_bigint(false)
                .into_expr(),
        );
        let s_hi0 = jsast::expr_to_string(
            &I64PairExpr::new(Int32Expr::from_i32(jsast::id("lo")), Int32Expr::lit(0))
                .into_bigint(true)
                .into_expr(),
        );
        let u_lo0 = jsast::expr_to_string(
            &I64PairExpr::new(Int32Expr::lit(0), Int32Expr::from_i32(jsast::id("hi")))
                .into_bigint(false)
                .into_expr(),
        );
        let s_lo0 = jsast::expr_to_string(
            &I64PairExpr::new(Int32Expr::lit(0), Int32Expr::from_i32(jsast::id("hi")))
                .into_bigint(true)
                .into_expr(),
        );
        assert!(
            !u_hi0.contains("<<") && !u_hi0.contains("BigInt(0)"),
            "unsigned hi==0 must elide shift & BigInt(0): {u_hi0}"
        );
        assert!(
            !s_hi0.contains("<<") && !s_hi0.contains("BigInt(0)"),
            "signed hi==0 (bit 63 == 0) must elide shift & BigInt(0): {s_hi0}"
        );
        assert!(
            !u_lo0.contains('|') && !u_lo0.contains("BigInt(0)"),
            "unsigned lo==0 must elide | BigInt(0): {u_lo0}"
        );
        assert!(
            !s_lo0.contains('|') && !s_lo0.contains("BigInt(0)"),
            "signed lo==0 must elide | BigInt(0): {s_lo0}"
        );
        let script = format!(
            r#"
const uHi0 = (lo) => ({u_hi0});
const sHi0 = (lo) => ({s_hi0});
const uLo0 = (hi) => ({u_lo0});
const sLo0 = (hi) => ({s_lo0});
for (const v of [0, 1, 0x7fffffff, -0x80000000, -1]) {{
  const expectU = BigInt(v >>> 0);
  if (uHi0(v) !== expectU) throw new Error(`uHi0(${{v}}): got ${{uHi0(v)}}, expected ${{expectU}}`);
  if (sHi0(v) !== expectU) throw new Error(`sHi0(${{v}}): got ${{sHi0(v)}}, expected ${{expectU}}`);
  const expectULo0 = BigInt(v >>> 0) << 32n;
  const expectSLo0 = BigInt(v | 0) << 32n;
  if (uLo0(v) !== expectULo0) throw new Error(`uLo0(${{v}}): got ${{uLo0(v)}}, expected ${{expectULo0}}`);
  if (sLo0(v) !== expectSLo0) throw new Error(`sLo0(${{v}}): got ${{sLo0(v)}}, expected ${{expectSLo0}}`);
}}
"#
        );
        run_node("i64_pair_into_bigint_zero_hi_and_zero_lo", &script);
    }

    #[test]
    fn per_value_cross_sign_taint_preserves_unrelated_bigint_cmp_and_safe_int53_mul_fast_paths() {
        const U64: TypeId = TypeId(0);
        const I64: TypeId = TypeId(1);
        const U16: TypeId = TypeId(2);
        const U32: TypeId = TypeId(3);
        const BOOL: TypeId = TypeId(4);

        let mut interns = Interns::default();
        interns.intern_type(int_desc(U64, false, 64, IntRepr::BigInt));
        interns.intern_type(int_desc(I64, true, 64, IntRepr::BigInt));
        interns.intern_type(int_desc(U16, false, 16, IntRepr::Number));
        interns.intern_type(int_desc(U32, false, 32, IntRepr::Number));
        interns.intern_type(base_desc(BOOL, TypeKind::Bool, 1));
        let empty_flat = crate::plan::flat_i64_array::FlatI64ArrayPlan::default();

        // 1. One cross-sign cast (`x_i64 as u64 == y_u64`) in the same function MUST NOT disable
        //    direct BigInt comparison on unrelated untainted params (`a_u64 == b_u64`).
        let mut b1 = FuncBuilder::new(item(960), sig(vec![I64, U64, U64, U64], BOOL));
        let x_i64 = b1.param(I64, NO_ORIGIN);
        let y_u64 = b1.param(U64, NO_ORIGIN);
        let a_u64 = b1.param(U64, NO_ORIGIN);
        let b_u64 = b1.param(U64, NO_ORIGIN);
        let x_as_u64 = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: x_i64,
                from: I64,
                to: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let cross_eq = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: x_as_u64,
                r: y_u64,
                ty: U64,
            },
            BOOL,
            NO_ORIGIN,
        );
        let clean_eq = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: a_u64,
                r: b_u64,
                ty: U64,
            },
            BOOL,
            NO_ORIGIN,
        );
        let both = b1.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::BitAnd,
                l: cross_eq,
                r: clean_eq,
                ty: BOOL,
            },
            BOOL,
            NO_ORIGIN,
        );
        b1.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(both)));
        let mixed =
            lower_func_e2e_with_flat("mixed_cross_and_clean", b1.finish(), &interns, &empty_flat);
        let mixed_js = jsast::stmt_to_string(&mixed.item.decl);
        assert!(
            mixed_js.contains("$v2 === $v3") || mixed_js.contains("$v2===$v3"),
            "unrelated u64 params must still use direct BigInt === despite cross-sign cast elsewhere:\n{mixed_js}"
        );

        // 2. Widening `u16 as u64 * u16 as u64`: product <= (2^16-1)^2 < 2^32 -> single Math.imul,
        //    zero `INV_2_32` / `0.5` / `HELPER_MUL`.
        let mut b2 = FuncBuilder::new(item(961), sig(vec![U16, U16], U64));
        let p_a = b2.param(U16, NO_ORIGIN);
        let p_b = b2.param(U16, NO_ORIGIN);
        let a64 = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: p_a,
                from: U16,
                to: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let b64 = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: p_b,
                from: U16,
                to: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let prod = b2.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Mul,
                l: a64,
                r: b64,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b2.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(prod)));
        let u16_mul = lower_func_e2e_with_flat("u16_mul_u64", b2.finish(), &interns, &empty_flat);
        let u16_mul_js = jsast::stmt_to_string(&u16_mul.item.decl);
        assert!(
            !u16_mul_js.contains("2.3283064365386963e-10") && !u16_mul_js.contains(HELPER_MUL),
            "u16*u16->u64 product fits in u32 and must emit zero hi-word f64 multiply:\n{u16_mul_js}"
        );

        // 3. Widening `u32 as u64 * u16 as u64`: product <= 2^48 < 2^53 (exact IEEE-754 safe int) ->
        //    must avoid `+ 0.5` rounding bias and `HELPER_MUL`.
        let mut b3 = FuncBuilder::new(item(962), sig(vec![U32, U16], U64));
        let q_a = b3.param(U32, NO_ORIGIN);
        let q_b = b3.param(U16, NO_ORIGIN);
        let qa64 = b3.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: q_a,
                from: U32,
                to: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let qb64 = b3.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: q_b,
                from: U16,
                to: U64,
            },
            U64,
            NO_ORIGIN,
        );
        let prod53 = b3.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Mul,
                l: qa64,
                r: qb64,
                ty: U64,
            },
            U64,
            NO_ORIGIN,
        );
        b3.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(prod53)));
        let safe53_mul =
            lower_func_e2e_with_flat("u32_u16_mul_u64", b3.finish(), &interns, &empty_flat);
        let safe53_mul_js = jsast::stmt_to_string(&safe53_mul.item.decl);
        assert!(
            !safe53_mul_js.contains("+ 0.5") && !safe53_mul_js.contains(HELPER_MUL),
            "u32*u16->u64 fits in 53-bit safe int and must omit + 0.5 rounding:\n{safe53_mul_js}"
        );

        let script = format!(
            r#"{mixed_js}
{u16_mul_js}
{safe53_mul_js}
if (mixed_cross_and_clean(-1n, 18446744073709551615n, 42n, 42n) !== true) throw new Error("mixed true failed");
if (mixed_cross_and_clean(-1n, 18446744073709551615n, 42n, 43n) !== false) throw new Error("mixed false failed");
if (u16_mul_u64(65535, 65535) !== 4294836225n) throw new Error("u16_mul_u64 max failed");
if (u32_u16_mul_u64(4294967295, 65535) !== 281470681677825n) throw new Error("u32_u16_mul_u64 max failed");
"#
        );
        run_node("per_value_cross_sign_and_safe_int53_mul", &script);
    }
}

#[test]
fn volatile_fresh_pair_fresh_overflow_and_divrem_settle_safely() {
    with_cx(|cx, stmts| {
        // 1. Settled FreshPair emits zero statements on `settle`.
        let settled = FreshPair::settled(I64PairExpr::from_names("a_lo", "a_hi"));
        let before = stmts.len();
        let durable = settled.settle(cx, stmts);
        assert_eq!(stmts.len(), before);
        assert_eq!(durable, I64PairExpr::from_names("a_lo", "a_hi"));

        // 2. VolatileHi (`div_rem_pair` on dynamic divisor) captures `$__mires_i64_hi` on
        //    `settle`, or writes directly to `dst$hi = $__mires_i64_hi` on `assign_to` with no
        //    extra temp.
        stmts.clear();
        let fresh_div = div_rem_pair(
            cx,
            stmts,
            false,
            false,
            I64PairExpr::from_names("al", "ah"),
            I64PairExpr::from_names("bl", "bh"),
        );
        assert!(matches!(fresh_div, FreshPair::VolatileHi { .. }));
        let settled_div = fresh_div.settle(cx, stmts);
        let settle_js = jsast::program_to_string(stmts);
        assert!(
            settle_js.contains(HELPER_HI),
            "settling VolatileHi must capture {HELPER_HI} into a temp:\n{settle_js}"
        );
        assert_ne!(jsast::expr_to_string(settled_div.hi.as_expr()), HELPER_HI);

        stmts.clear();
        let fresh_assign = div_rem_pair(
            cx,
            stmts,
            true,
            true,
            I64PairExpr::from_names("al", "ah"),
            I64PairExpr::from_names("bl", "bh"),
        );
        fresh_assign.assign_to(cx, stmts, "dst$lo", "dst$hi");
        let assign_js = jsast::program_to_string(stmts);
        assert!(
            assign_js.contains(&format!("dst$hi = {HELPER_HI};")),
            "assign_to must read {HELPER_HI} directly without an intermediate temp:\n{assign_js}"
        );

        // 3. `div_rem_both_pair` returns `DivRemPairs { quot: VolatileHi, rem: VolatileBoth }`.
        stmts.clear();
        let DivRemPairs { quot, rem } = div_rem_both_pair(
            cx,
            stmts,
            false,
            I64PairExpr::from_names("al", "ah"),
            I64PairExpr::from_names("bl", "bh"),
        );
        assert!(matches!(quot, FreshPair::VolatileHi { .. }));
        assert!(matches!(rem, FreshPair::VolatileBoth { .. }));
        let q = quot.settle(cx, stmts);
        let r = rem.settle(cx, stmts);
        assert_ne!(jsast::expr_to_string(q.hi.as_expr()), HELPER_HI);
        assert_ne!(jsast::expr_to_string(r.lo.as_expr()), HELPER_RL);
        assert_ne!(jsast::expr_to_string(r.hi.as_expr()), HELPER_RH);

        // 4. `FreshOverflow` + `FreshBool`: AddWithOverflow is settled; MulWithOverflow is
        //    volatile on both `hi` and `ovf`.
        stmts.clear();
        let add_ovf: FreshOverflow = with_overflow_pair(
            cx,
            stmts,
            mires_object::jir::semantic::BinaryOp::AddWithOverflow,
            false,
            I64PairExpr::from_names("al", "ah"),
            I64PairExpr::from_names("bl", "bh"),
        );
        assert!(matches!(add_ovf.pair, FreshPair::Settled(_)));
        assert!(matches!(add_ovf.ovf, FreshBool::Settled(_)));
        let _ = add_ovf.settle(cx, stmts);

        stmts.clear();
        let mul_ovf: FreshOverflow = with_overflow_pair(
            cx,
            stmts,
            mires_object::jir::semantic::BinaryOp::MulWithOverflow,
            true,
            I64PairExpr::from_names("al", "ah"),
            I64PairExpr::from_names("bl", "bh"),
        );
        assert!(matches!(mul_ovf.pair, FreshPair::VolatileHi { .. }));
        assert!(matches!(mul_ovf.ovf, FreshBool::Volatile(_)));
        let (mul_pair_res, mul_flag) = mul_ovf.settle(cx, stmts);
        assert_ne!(jsast::expr_to_string(mul_pair_res.hi.as_expr()), HELPER_HI);
        assert_ne!(jsast::expr_to_string(&mul_flag), HELPER_OVF);

        // 5. Direct `Volatile<Int32Expr>` / `Volatile<Expr>` round-trip & `snapshot_if_mentions`.
        stmts.clear();
        let v_hi: Volatile<Int32Expr> = Volatile::new(Int32Expr::ident(HELPER_HI));
        let s_hi = v_hi.settle(cx, stmts);
        assert_ne!(jsast::expr_to_string(s_hi.as_expr()), HELPER_HI);
        let v_ovf: Volatile<Expr> = Volatile::new(jsast::id(HELPER_OVF));
        let s_ovf = v_ovf.settle(cx, stmts);
        assert_ne!(jsast::expr_to_string(&s_ovf), HELPER_OVF);

        stmts.clear();
        let mut aliased = FreshPair::settled(I64PairExpr::from_names("x$lo", "x$hi"));
        aliased.snapshot_if_mentions(cx, stmts, &["x$lo"]);
        let aliased_settled = aliased.settle(cx, stmts);
        assert_ne!(jsast::expr_to_string(aliased_settled.lo.as_expr()), "x$lo");
        assert_eq!(jsast::expr_to_string(aliased_settled.hi.as_expr()), "x$hi");

        // 6. Named domain structs: `OrderingExprs` and `SlotParts`.
        stmts.clear();
        let ord = three_way_ordering(
            cx,
            stmts,
            true,
            I64PairExpr::from_names("al", "ah"),
            I64PairExpr::from_names("bl", "bh"),
            OrderingExprs::signs(),
        );
        assert!(jsast::expr_to_string(&ord).contains("-1"));
        let slot = SlotParts::new(jsast::id("buf"), jsast::id("off"));
        assert_eq!(jsast::expr_to_string(&slot.buf), "buf");
        assert_eq!(jsast::expr_to_string(&slot.off), "off");
    });
}
