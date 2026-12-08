use std::collections::BTreeSet;

use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};
use rcgjs_object::item::JsName;
use rcgjs_object::jir::types::TypeId;
use rcgjs_object::opts::Profile;

use super::super::JsCx;
use super::arith::add_pair_typed;
use super::bitwise::{fold_bit_or_i32, fold_cond_i32, fold_shl, fold_shr_signed};
use super::*;
use mires_jir_ssa::repr::{FuncBuilder, RTerm};
use rcgjs_object::jir::interns::Interns;
use rcgjs_object::jir::semantic::{AbiSignature, DefinitionId, ItemId, Signature};
use rcgjs_object::jir::summary::ItemSummary;
use rcgjs_object::opts::Opts;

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
                inline: rcgjs_object::jir::semantic::InlineHint::None,
            },
            arguments: Vec::new(),
            result: TypeId(1),
        },
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let func = b.finish();
    let interns = Interns::new();
    let opts = Opts::default();
    let plan = crate::lower::fuse::plan(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(rcgjs_object::item::JsName::from("test"), None);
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

    let big_u = I64PairExpr::new(Int32Expr::ident("lo"), Int32Expr::ident("hi")).into_bigint(false);
    let big_s = I64PairExpr::new(Int32Expr::ident("lo"), Int32Expr::ident("hi")).into_bigint(true);
    assert_eq!(
        big_u.into_expr(),
        pack_bigint(false, jsast::id("lo"), jsast::id("hi"))
    );
    assert_eq!(
        big_s.into_expr(),
        pack_bigint(true, jsast::id("lo"), jsast::id("hi"))
    );

    let unpacked = I64PairExpr::from_bigint_to_pair(BigIntExpr::from_bigint(jsast::id("b")));
    assert_eq!(unpacked.into_pair(), unpack_bigint_exprs(jsast::id("b")));

    with_cx(|cx, stmts| {
        let sum = add_pair_typed(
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
        let (lo, hi) = shl_pair(
            cx,
            stmts,
            (jsast::num(1.0), jsast::num(0.0)),
            jsast::id("f"),
        );
        let lo_s = jsast::expr_to_string(&lo);
        let hi_s = jsast::expr_to_string(&hi);
        assert!(
            !lo_s.contains("0 <<") && !hi_s.contains("0 <<"),
            "{lo_s} / {hi_s}"
        );
        assert!(!hi_s.contains(">>> 1"), "{hi_s}");

        // (v, 0) << 8: no `0 << 8 |`
        let (lo8, hi8) = shl_pair(
            cx,
            stmts,
            (jsast::id("v"), jsast::num(0.0)),
            jsast::num(8.0),
        );
        assert_eq!(jsast::expr_to_string(&lo8), "v << 8");
        assert_eq!(jsast::expr_to_string(&hi8), "v >>> 24");

        // (v, 0) >>> k (unsigned dynamic shift): folds hi to 0 and keeps | 0 on lo
        let (rlo, rhi) = shr_pair(
            cx,
            stmts,
            false,
            (jsast::id("v"), jsast::num(0.0)),
            jsast::id("k"),
        );
        let rlo_s = jsast::expr_to_string(&rlo);
        assert!(!rlo_s.contains("0 <<"), "{rlo_s}");
        assert!(
            rlo_s.contains("| 0"),
            "dynamic u32>>>k must stay Int32: {rlo_s}"
        );
        assert_eq!(jsast::expr_to_string(&rhi), "0");

        // rotate_left((v, 0), 8): folds zero lane terms away
        let (rot_lo, rot_hi) = rotate_pair(
            cx,
            stmts,
            true,
            (jsast::id("v"), jsast::num(0.0)),
            jsast::num(8.0),
        );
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
        let (lo, hi) = shl_pair(cx, stmts, (jsast::num(0.0), jsast::num(0.0)), bump(1.0));
        assert_eq!(jsast::expr_to_string(&lo), "0");
        assert_eq!(jsast::expr_to_string(&hi), "0");
        assert!(stmts_contain(stmts, "bump(1)"), "{stmts:?}");
    });
    with_cx(|cx, stmts| {
        let (lo, hi) = shr_pair(
            cx,
            stmts,
            false,
            (jsast::num(0.0), jsast::num(0.0)),
            bump(2.0),
        );
        assert_eq!(jsast::expr_to_string(&lo), "0");
        assert_eq!(jsast::expr_to_string(&hi), "0");
        assert!(stmts_contain(stmts, "bump(2)"), "{stmts:?}");
    });
    with_cx(|cx, stmts| {
        let (lo, hi) = shr_pair(
            cx,
            stmts,
            true,
            (jsast::num(0.0), jsast::num(0.0)),
            bump(3.0),
        );
        assert_eq!(jsast::expr_to_string(&lo), "0");
        assert_eq!(jsast::expr_to_string(&hi), "0");
        assert!(stmts_contain(stmts, "bump(3)"), "{stmts:?}");
    });
    with_cx(|cx, stmts| {
        let (lo, hi) = rotate_pair(
            cx,
            stmts,
            true,
            (jsast::num(0.0), jsast::num(0.0)),
            bump(4.0),
        );
        assert_eq!(jsast::expr_to_string(&lo), "0");
        assert_eq!(jsast::expr_to_string(&hi), "0");
        assert!(stmts_contain(stmts, "bump(4)"), "{stmts:?}");
    });

    // Constant shifts dropping one lane (`k >= 32`) & `0u64 * call()`
    with_cx(|cx, stmts| {
        let (lo, hi) = shl_pair(cx, stmts, (bump(5.0), bump(6.0)), jsast::num(32.0));
        assert!(stmts_contain(stmts, "bump(5)"), "{stmts:?}");
        assert!(stmts_contain(stmts, "bump(6)"), "{stmts:?}");
        assert_eq!(jsast::expr_to_string(&lo), "0");
        assert!(!jsast::expr_to_string(&hi).is_empty());
    });
    with_cx(|cx, stmts| {
        let (lo, hi) = shr_pair(cx, stmts, false, (bump(7.0), bump(8.0)), jsast::num(40.0));
        assert!(stmts_contain(stmts, "bump(7)"), "{stmts:?}");
        assert!(stmts_contain(stmts, "bump(8)"), "{stmts:?}");
        assert_eq!(jsast::expr_to_string(&hi), "0");
        assert!(jsast::expr_to_string(&lo).contains(">>> 8"));
    });
    with_cx(|cx, stmts| {
        let (lo, hi) = mul_pair(
            cx,
            stmts,
            (jsast::num(0.0), jsast::num(0.0)),
            (bump(9.0), bump(10.0)),
        );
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
        (jsast::num(0.0), jsast::num(0.0)),
        (bump(15.0), bump(16.0)),
    );
    assert!(jsast::expr_to_string(&and_lo).contains("bump(15)"));
    assert!(jsast::expr_to_string(&and_hi).contains("bump(16)"));
    let (or_lo, or_hi) = bitwise_pair(
        JsBinOp::BitOr,
        (jsast::num(-1.0), jsast::num(-1.0)),
        (bump(17.0), bump(18.0)),
    );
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
            literal_pair((-100i64) as u64 as u128),
            literal_pair(7u128),
        );
        assert_eq!(const_i32(&lo), Some(-14));
        assert_eq!(const_i32(&hi), Some(-1));

        // Unsigned power-of-two div & rem strength-reduce inline (zero helper calls)
        let (qlo, qhi) = div_rem_pair(
            cx,
            stmts,
            false,
            false,
            (jsast::id("al"), jsast::id("ah")),
            literal_pair(16u128),
        );
        assert!(!jsast::expr_to_string(&qlo).contains("$__mires_i64_"));
        assert_eq!(jsast::expr_to_string(&qhi), "ah >>> 4");

        let (rlo, rhi) = div_rem_pair(
            cx,
            stmts,
            false,
            true,
            (jsast::id("al"), jsast::id("ah")),
            literal_pair(16u128),
        );
        assert_eq!(jsast::expr_to_string(&rlo), "al & 15");
        assert_eq!(jsast::expr_to_string(&rhi), "0");

        // Dynamic divisor dispatches to monomorphic 4-arg helpers
        stmts.clear();
        let _ = div_rem_pair(
            cx,
            stmts,
            true,
            false,
            (jsast::id("al"), jsast::id("ah")),
            (jsast::id("bl"), jsast::id("bh")),
        );
        let s0 = jsast::stmt_to_string(&stmts[0]);
        assert!(
            s0.contains("$__mires_i64_sdiv(al, ah, bl, bh)"),
            "expected specialized sdiv: {s0}"
        );

        stmts.clear();
        let _ = div_rem_pair(
            cx,
            stmts,
            false,
            true,
            (jsast::id("al"), jsast::id("ah")),
            (jsast::id("bl"), jsast::id("bh")),
        );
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
            definition: rcgjs_object::jir::semantic::DefinitionId {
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
                inline: rcgjs_object::jir::semantic::InlineHint::None,
            },
            arguments: Vec::new(),
            result: TypeId(1),
        },
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let func = b.finish();
    let interns = Interns::new();
    let opts = Opts::from_link(rcgjs_object::opts::LinkOpts {
        optimizer: rcgjs_object::opts::OptimizerConfig::on(),
        profile: Some(Profile::ReleaseSpeed),
        ..rcgjs_object::opts::LinkOpts::default()
    });
    let plan = crate::lower::fuse::plan(&func, None, &interns.types, &interns, &opts);
    let summary = ItemSummary::synthetic_available(rcgjs_object::item::JsName::from("test"), None);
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
            (jsast::id("al"), jsast::id("ah")),
            (jsast::id("bl"), jsast::id("bh")),
        );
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
            (jsast::id("al"), jsast::num(0.0)),
            (jsast::id("bl"), jsast::num(0.0)),
        );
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
        !lo32_js.contains(HELPER_MUL) && !lo32_js.contains(HELPER_HI),
        "zero-hi mul_pair must inline cleanly:\n{lo32_js}"
    );

    let script = format!(
        r#"{full_js}
{lo32_js}
const toPair = x => [Number(BigInt.asIntN(32, x)), Number(BigInt.asIntN(32, x >> 32n))];
const fromPair = (lo, hi) => (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
const edges = [
  0n, 1n, 2n, 3n, 65535n, 65536n, 0x7fffffffn, 0x80000000n, 0xffffffffn,
  0x100000000n, 0x100000001n, 0x7fffffffffffffffn, 0x8000000000000000n,
  0xffffffffffffffffn, 0x9e3779b97f4a7c15n, 0xfffeffff0001ffffn,
];
for (const a of edges) {{
  for (const b of edges) {{
const [al, ah] = toPair(a), [bl, bh] = toPair(b);
const [rl, rh] = mul64(al, ah, bl, bh);
const exp = BigInt.asUintN(64, a * b);
if (fromPair(rl, rh) !== exp) {{
  throw new Error(`mul64 mismatch ${{a}} * ${{b}}: got ${{fromPair(rl, rh)}} exp ${{exp}}`);
}}
  }}
}}
for (const a of [0n, 1n, 65535n, 65536n, 0x7fffffffn, 0x80000000n, 0xffffffffn]) {{
  for (const b of [0n, 1n, 65535n, 65536n, 0x7fffffffn, 0x80000000n, 0xffffffffn]) {{
const [rl, rh] = mul32to64(Number(BigInt.asIntN(32, a)), Number(BigInt.asIntN(32, b)));
if (fromPair(rl, rh) !== a * b) throw new Error(`mul32to64 mismatch ${{a}} * ${{b}}`);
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
                (jsast::id("al"), jsast::id("ah")),
                literal_pair(v),
            );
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
fn bool_to_i32_always_emits_smi_ternary() {
    let cond = jsast::binary(
        JsBinOp::Lt,
        jsast::u32_wrap(jsast::id("a")),
        jsast::u32_wrap(jsast::id("b")),
    );
    assert_eq!(
        jsast::expr_to_string(Int32Expr::from_bool(cond).as_expr()),
        "a >>> 0 < b >>> 0 ? 1 : 0"
    );
}

mod workstream_b_tests {
    use std::collections::BTreeSet;

    use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
    use mires_jir_ssa::repr::{
        Func, FuncBuilder, OpKind, Proj, RAssertMessage, RTerm, Root, ValueId,
    };
    use mires_jsast::jsast;
    use rcgjs_object::index_vec::IndexVec;
    use rcgjs_object::item::JsName;
    use rcgjs_object::jir::interns::Interns;
    use rcgjs_object::jir::origin::{CallerLocation, OriginId};
    use rcgjs_object::jir::semantic::{
        AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, ConstTree, DefinitionId, FnBody,
        InlineHint, ItemId, Signature, TypeId,
    };
    use rcgjs_object::jir::summary::ItemSummary;
    use rcgjs_object::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, IntRepr, JsFacts, LayoutFacts, PointerForm,
        TypeDescriptor, TypeKind,
    };
    use rcgjs_object::opts::{LinkOpts, OptimizerConfig, Opts, Profile};

    use mires_jir_ssa::repr::{RBlockId, RCallee};
    use rcgjs_object::jir::semantic::CastKind;
    use rcgjs_object::jir::types::AdtKind;

    use super::super::*;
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
                int: None,
                is_indirect: size == 0,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr: None,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    fn int_desc(id: TypeId, signed: bool, bits: u32, _repr: IntRepr) -> TypeDescriptor {
        let width = rcgjs_object::jir::types::IntWidth::from_bits(bits).unwrap();
        let mut d = base_desc(
            id,
            TypeKind::Integer { signed, width },
            u64::from(width.bytes()),
        );
        d.js.int = Some(IntFacts { signed, width });
        d
    }

    fn ref_desc(id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm) -> TypeDescriptor {
        let mut d = base_desc(id, TypeKind::Reference { pointee, mutable }, 4);
        d.js.pointer_form = Some(form);
        d
    }

    fn array_desc(id: TypeId, element: TypeId, length: u64) -> TypeDescriptor {
        let mut d = base_desc(id, TypeKind::Array { element, length }, length * 8);
        d.js.is_indirect = true;
        d.js.needs_clone = true;
        d.js.fields = vec![FieldDescriptor {
            key: FieldKey::Index(0),
            ty: element,
            offset: 0,
        }];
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
                kind: rcgjs_object::jir::types::AdtKind::Struct {
                    name: s_name,
                    fields: fields.clone(),
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            16,
        );
        st.js.is_indirect = true;
        st.js.needs_clone = true;
        st.js.fields = fields;
        interns.intern_type(st);
        interns.intern_type(array_desc(ARR_U64_4, U64, 4));
        interns.intern_type(ref_desc(MUT_ARR4, ARR_U64_4, true, PointerForm::Thin));
        interns
    }

    fn lower_fn(name: &str, func: &Func, interns: &Interns, profile: Profile) -> String {
        let opts = Opts::from_link(LinkOpts {
            optimizer: OptimizerConfig::on(),
            profile: Some(profile),
            ..LinkOpts::default()
        });
        let plan = fuse::plan(func, None, &interns.types, interns, &opts);
        let structured =
            structure::structure(func, &plan, &interns.types, false).expect("structure");
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let js_name = JsName::new(name.to_owned());
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: &body,
            origins: None,
            interns,
            table: &interns.types,
            opts: &opts,
            items: crate::lower::js::host::EMPTY_ITEMS,
            drop_glue: crate::lower::js::host::EMPTY_DROP_GLUE,
            vtables: &crate::lower::js::unsize::EMPTY_VTABLES,
            phase: crate::lower::LoweringPhase::CostTrial { abi: None },
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            byte_views: crate::analysis::byte_views::ByteViewPlan::default(),
            heap: None,
            nested_clone: crate::lower::NestedClone::default(),
            str_repr: crate::lower::StrWireRepr::from_opts(&opts),
            track_panic_unwind: false,
        };
        let item = function::lower(&input, func, &plan, structured.region)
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
                bytes: 8,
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
                bytes: 4,
            }),
            USIZE,
            NO_ORIGIN,
        )
    }

    fn direct_call(
        b: &mut FuncBuilder,
        bb: RBlockId,
        callee_item: ItemId,
        link_name: rcgjs_object::jir::interns::StrId,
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
        intervening_call: Option<rcgjs_object::jir::interns::StrId>,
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
                    bytes: 8,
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
                OpKind::Const(ConstTree::Scalar { bits: 1, bytes: 1 }),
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
                    bytes: 8,
                },
                ConstTree::Scalar {
                    bits: 0x0000_0003_0000_0004,
                    bytes: 8,
                },
                ConstTree::Scalar {
                    bits: 0x0000_0005_0000_0006,
                    bytes: 8,
                },
                ConstTree::Scalar {
                    bits: 0x0000_0007_0000_0008,
                    bytes: 8,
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
        use rcgjs_object::jir::types::{
            AdtMeta, EnumTagLayout, IntWidth, Niche, SpecializedEnumRepr, TransparentField,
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
                              struct_name: rcgjs_object::jir::interns::StrId,
                              def_seed: u64,
                              niche_start: u128,
                              valid_range: (u128, u128),
                              specialize_null_niche: bool| {
            let mut pat = base_desc(pat_id, TypeKind::Pattern(base_int), 8);
            pat.js.peeled = base_int;
            pat.js.int = Some(IntFacts {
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
                    kind: AdtKind::Struct {
                        name: struct_name,
                        fields: vec![nz_field.clone()],
                    },
                    meta: AdtMeta::default(),
                },
                8,
            );
            nz.js.transparent = Some(TransparentField {
                field: 0,
                ty: pat_id,
            });
            nz.js.peeled = base_int;
            nz.js.int = Some(IntFacts {
                signed,
                width: IntWidth::W64,
            });
            nz.js.fields = vec![nz_field];
            interns.intern_type(nz);

            let variants = vec![
                VariantDescriptor {
                    name: none_name,
                    fields: Vec::new(),
                    logical_discr: 0,
                },
                VariantDescriptor {
                    name: some_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(f0_name),
                        ty: nz_id,
                        offset: 0,
                    }],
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
                    kind: AdtKind::Enum {
                        variants,
                        tag_layout: EnumTagLayout::Niche(Niche {
                            untagged_variant: 1,
                            niche_field: vec![0, 0],
                            niche_start,
                            valid_range,
                        }),
                        result_ok_variant: None,
                        tag_key: None,
                    },
                    meta: AdtMeta::default(),
                },
                8,
            );
            opt.js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
            interns.intern_type(opt);
            if specialize_null_niche {
                interns.types.set_specialized_enum_repr(
                    opt_id,
                    SpecializedEnumRepr::NullNiche {
                        none_variant: 0,
                        some_variant: 1,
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
                kind: AdtKind::Enum {
                    variants: vec![
                        VariantDescriptor {
                            name: none_name,
                            fields: Vec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: some_name,
                            fields: vec![FieldDescriptor {
                                key: FieldKey::Name(f0_name),
                                ty: U64,
                                offset: 8,
                            }],
                            logical_discr: 1,
                        },
                    ],
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            16,
        );
        opt_direct.js.enum_repr = Some(WireEnumRepr::Tag { fieldless: false });
        interns.intern_type(opt_direct);
        interns.types.set_specialized_enum_repr(
            opt_u64_direct,
            SpecializedEnumRepr::NullNiche {
                none_variant: 0,
                some_variant: 1,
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
                variant: 1,
                fields: vec![ConstTree::Scalar {
                    bits: i64::MIN as u64 as u128,
                    bytes: 8,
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
            d.js.pointer_form = Some(form);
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
                op: rcgjs_object::jir::semantic::UnaryOp::PtrMetadata,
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
            d.js.pointer_form = Some(form);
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
            let opts = Opts::from_link(LinkOpts {
                optimizer: OptimizerConfig::on(),
                profile: Some(Profile::ReleaseSpeed),
                ..LinkOpts::default()
            });
            let plan = fuse::plan(func, None, &interns.types, &interns, &opts);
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
            analyze_i64_function(func, &plan, &interns.types, &defs, &carried, None, None)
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
            OpKind::Const(ConstTree::Scalar { bits: 64, bytes: 4 }),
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
}
