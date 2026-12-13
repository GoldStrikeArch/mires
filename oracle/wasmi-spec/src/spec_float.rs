#![forbid(unsafe_code)]

use wasm_encoder::{Instruction as I, ValType};
use wasmi::TrapCode;

use crate::harness::{ModuleBuilder, SpecLog, WasmRunner};

fn build_float_module() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let i32t = ValType::I32;
    let i64t = ValType::I64;
    let f32t = ValType::F32;
    let f64t = ValType::F64;

    // f32 ops
    m.add_binary_op("f32_add", f32t, f32t, I::F32Add);
    m.add_binary_op("f32_sub", f32t, f32t, I::F32Sub);
    m.add_binary_op("f32_mul", f32t, f32t, I::F32Mul);
    m.add_binary_op("f32_div", f32t, f32t, I::F32Div);
    m.add_unary_op("f32_sqrt", f32t, f32t, I::F32Sqrt);
    m.add_unary_op("f32_abs", f32t, f32t, I::F32Abs);
    m.add_unary_op("f32_neg", f32t, f32t, I::F32Neg);
    m.add_binary_op("f32_copysign", f32t, f32t, I::F32Copysign);
    m.add_unary_op("f32_ceil", f32t, f32t, I::F32Ceil);
    m.add_unary_op("f32_floor", f32t, f32t, I::F32Floor);
    m.add_unary_op("f32_trunc", f32t, f32t, I::F32Trunc);
    m.add_unary_op("f32_nearest", f32t, f32t, I::F32Nearest);
    m.add_binary_op("f32_min", f32t, f32t, I::F32Min);
    m.add_binary_op("f32_max", f32t, f32t, I::F32Max);
    m.add_binary_op("f32_eq", f32t, i32t, I::F32Eq);
    m.add_binary_op("f32_ne", f32t, i32t, I::F32Ne);
    m.add_binary_op("f32_lt", f32t, i32t, I::F32Lt);
    m.add_binary_op("f32_le", f32t, i32t, I::F32Le);
    m.add_binary_op("f32_gt", f32t, i32t, I::F32Gt);
    m.add_binary_op("f32_ge", f32t, i32t, I::F32Ge);

    // f64 ops
    m.add_binary_op("f64_add", f64t, f64t, I::F64Add);
    m.add_binary_op("f64_sub", f64t, f64t, I::F64Sub);
    m.add_binary_op("f64_mul", f64t, f64t, I::F64Mul);
    m.add_binary_op("f64_div", f64t, f64t, I::F64Div);
    m.add_unary_op("f64_sqrt", f64t, f64t, I::F64Sqrt);
    m.add_unary_op("f64_abs", f64t, f64t, I::F64Abs);
    m.add_unary_op("f64_neg", f64t, f64t, I::F64Neg);
    m.add_binary_op("f64_copysign", f64t, f64t, I::F64Copysign);
    m.add_unary_op("f64_ceil", f64t, f64t, I::F64Ceil);
    m.add_unary_op("f64_floor", f64t, f64t, I::F64Floor);
    m.add_unary_op("f64_trunc", f64t, f64t, I::F64Trunc);
    m.add_unary_op("f64_nearest", f64t, f64t, I::F64Nearest);
    m.add_binary_op("f64_min", f64t, f64t, I::F64Min);
    m.add_binary_op("f64_max", f64t, f64t, I::F64Max);
    m.add_binary_op("f64_eq", f64t, i32t, I::F64Eq);
    m.add_binary_op("f64_ne", f64t, i32t, I::F64Ne);
    m.add_binary_op("f64_lt", f64t, i32t, I::F64Lt);
    m.add_binary_op("f64_le", f64t, i32t, I::F64Le);
    m.add_binary_op("f64_gt", f64t, i32t, I::F64Gt);
    m.add_binary_op("f64_ge", f64t, i32t, I::F64Ge);

    // Int -> Float conversions
    m.add_unary_op("f32_convert_i32_s", i32t, f32t, I::F32ConvertI32S);
    m.add_unary_op("f32_convert_i32_u", i32t, f32t, I::F32ConvertI32U);
    m.add_unary_op("f32_convert_i64_s", i64t, f32t, I::F32ConvertI64S);
    m.add_unary_op("f32_convert_i64_u", i64t, f32t, I::F32ConvertI64U);
    m.add_unary_op("f64_convert_i32_s", i32t, f64t, I::F64ConvertI32S);
    m.add_unary_op("f64_convert_i32_u", i32t, f64t, I::F64ConvertI32U);
    m.add_unary_op("f64_convert_i64_s", i64t, f64t, I::F64ConvertI64S);
    m.add_unary_op("f64_convert_i64_u", i64t, f64t, I::F64ConvertI64U);

    // Trapping Float -> Int truncations
    m.add_unary_op("i32_trunc_f32_s", f32t, i32t, I::I32TruncF32S);
    m.add_unary_op("i32_trunc_f32_u", f32t, i32t, I::I32TruncF32U);
    m.add_unary_op("i32_trunc_f64_s", f64t, i32t, I::I32TruncF64S);
    m.add_unary_op("i32_trunc_f64_u", f64t, i32t, I::I32TruncF64U);
    m.add_unary_op("i64_trunc_f32_s", f32t, i64t, I::I64TruncF32S);
    m.add_unary_op("i64_trunc_f32_u", f32t, i64t, I::I64TruncF32U);
    m.add_unary_op("i64_trunc_f64_s", f64t, i64t, I::I64TruncF64S);
    m.add_unary_op("i64_trunc_f64_u", f64t, i64t, I::I64TruncF64U);

    // Saturating Float -> Int truncations
    m.add_unary_op("i32_trunc_sat_f32_s", f32t, i32t, I::I32TruncSatF32S);
    m.add_unary_op("i32_trunc_sat_f32_u", f32t, i32t, I::I32TruncSatF32U);
    m.add_unary_op("i32_trunc_sat_f64_s", f64t, i32t, I::I32TruncSatF64S);
    m.add_unary_op("i32_trunc_sat_f64_u", f64t, i32t, I::I32TruncSatF64U);
    m.add_unary_op("i64_trunc_sat_f32_s", f32t, i64t, I::I64TruncSatF32S);
    m.add_unary_op("i64_trunc_sat_f32_u", f32t, i64t, I::I64TruncSatF32U);
    m.add_unary_op("i64_trunc_sat_f64_s", f64t, i64t, I::I64TruncSatF64S);
    m.add_unary_op("i64_trunc_sat_f64_u", f64t, i64t, I::I64TruncSatF64U);

    // Demote / Promote / Reinterpret
    m.add_unary_op("f32_demote_f64", f64t, f32t, I::F32DemoteF64);
    m.add_unary_op("f64_promote_f32", f32t, f64t, I::F64PromoteF32);
    m.add_unary_op("i32_reinterpret_f32", f32t, i32t, I::I32ReinterpretF32);
    m.add_unary_op("f32_reinterpret_i32", i32t, f32t, I::F32ReinterpretI32);
    m.add_unary_op("i64_reinterpret_f64", f64t, i64t, I::I64ReinterpretF64);
    m.add_unary_op("f64_reinterpret_i64", i64t, f64t, I::F64ReinterpretI64);

    // Pure in-Wasm reinterpret roundtrips (register file bit fidelity)
    m.add_func(Some("rt_f32_via_i32"), &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::F32ReinterpretI32);
        f.instruction(&I::I32ReinterpretF32);
    });
    m.add_func(Some("rt_f64_via_i64"), &[i64t], &[i64t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::F64ReinterpretI64);
        f.instruction(&I::I64ReinterpretF64);
    });

    m.finish()
}

pub fn run_f32_spec() -> usize {
    let mut log = SpecLog::new("f32_spec");
    let mut vm = WasmRunner::instantiate(&build_float_module());

    let pzero = 0.0f32;
    let nzero = -0.0f32;
    let pinf = f32::INFINITY;
    let ninf = f32::NEG_INFINITY;
    let qnan = f32::from_bits(0x7fc0_0000);
    let subnormal = f32::from_bits(0x0000_0001);

    // add/sub/mul/div/sqrt exact bits
    let arith: &[(&str, f32, f32, u32)] = &[
        ("f32_add", pzero, pzero, pzero.to_bits()),
        ("f32_add", nzero, nzero, nzero.to_bits()),
        ("f32_add", nzero, pzero, pzero.to_bits()),
        ("f32_add", pzero, nzero, pzero.to_bits()),
        ("f32_add", 1.5, -1.5, pzero.to_bits()),
        ("f32_add", subnormal, subnormal, 0x0000_0002),
        ("f32_add", f32::MAX, f32::MAX, pinf.to_bits()),
        ("f32_sub", pzero, pzero, pzero.to_bits()),
        ("f32_sub", nzero, pzero, nzero.to_bits()),
        ("f32_sub", pzero, nzero, pzero.to_bits()),
        ("f32_sub", nzero, nzero, pzero.to_bits()),
        ("f32_sub", 1.25, 0.5, 0.75f32.to_bits()),
        ("f32_mul", -1.0, pzero, nzero.to_bits()),
        ("f32_mul", -1.0, nzero, pzero.to_bits()),
        ("f32_mul", -2.5, 4.0, (-10.0f32).to_bits()),
        ("f32_mul", f32::MIN_POSITIVE, 0.5, 0x0040_0000), // subnormal!
        ("f32_div", 1.0, pzero, pinf.to_bits()),
        ("f32_div", 1.0, nzero, ninf.to_bits()),
        ("f32_div", -1.0, pzero, ninf.to_bits()),
        ("f32_div", -1.0, nzero, pinf.to_bits()),
        ("f32_div", pzero, 1.0, pzero.to_bits()),
        ("f32_div", nzero, 1.0, nzero.to_bits()),
        ("f32_div", pzero, -1.0, nzero.to_bits()),
        ("f32_div", 1.0, pinf, pzero.to_bits()),
        ("f32_div", 1.0, ninf, nzero.to_bits()),
        ("f32_div", 7.0, 2.0, 3.5f32.to_bits()),
    ];
    for &(op, a, b, exp) in arith {
        let got: f32 = vm.call_ok(op, (a, b));
        log.assert_f32_bits(
            &format!("{op}(0x{:08x},0x{:08x})", a.to_bits(), b.to_bits()),
            got,
            exp,
        );
    }

    // Arithmetic NaN productions
    for &(op, a, b) in &[
        ("f32_add", pinf, ninf),
        ("f32_sub", pinf, pinf),
        ("f32_mul", pzero, pinf),
        ("f32_mul", nzero, ninf),
        ("f32_div", pzero, pzero),
        ("f32_div", pinf, ninf),
        ("f32_add", qnan, 1.0),
    ] {
        let got: f32 = vm.call_ok(op, (a, b));
        log.assert_f32_nan(
            &format!("{op}(0x{:08x},0x{:08x})", a.to_bits(), b.to_bits()),
            got,
            false,
        );
    }

    // sqrt
    for &(x, exp) in &[
        (pzero, pzero.to_bits()),
        (nzero, nzero.to_bits()),
        (4.0, 2.0f32.to_bits()),
        (2.25, 1.5f32.to_bits()),
        (pinf, pinf.to_bits()),
    ] {
        let got: f32 = vm.call_ok("f32_sqrt", x);
        log.assert_f32_bits(&format!("f32_sqrt(0x{:08x})", x.to_bits()), got, exp);
    }
    for &x in &[-1.0f32, ninf, qnan] {
        let got: f32 = vm.call_ok("f32_sqrt", x);
        log.assert_f32_nan(&format!("f32_sqrt(0x{:08x})", x.to_bits()), got, false);
    }

    // abs, neg, copysign
    for &x in &[pzero, nzero, 1.5, -1.5, subnormal, -subnormal, pinf, ninf] {
        let xb = x.to_bits();
        log.assert_f32_bits(
            &format!("f32_abs(0x{xb:08x})"),
            vm.call_ok("f32_abs", x),
            xb & 0x7fff_ffff,
        );
        log.assert_f32_bits(
            &format!("f32_neg(0x{xb:08x})"),
            vm.call_ok("f32_neg", x),
            xb ^ 0x8000_0000,
        );
        for &y in &[pzero, nzero, 1.0, -1.0, pinf, ninf] {
            let yb = y.to_bits();
            let expected = (xb & 0x7fff_ffff) | (yb & 0x8000_0000);
            log.assert_f32_bits(
                &format!("f32_copysign(0x{xb:08x},0x{yb:08x})"),
                vm.call_ok("f32_copysign", (x, y)),
                expected,
            );
        }
    }

    // Rounding: ceil, floor, trunc, nearest (ties-to-even!)
    let round_cases: &[(f32, f32, f32, f32, f32)] = &[
        // (input, ceil, floor, trunc, nearest)
        (pzero, pzero, pzero, pzero, pzero),
        (nzero, nzero, nzero, nzero, nzero),
        (pinf, pinf, pinf, pinf, pinf),
        (ninf, ninf, ninf, ninf, ninf),
        (0.25, 1.0, pzero, pzero, pzero),
        (-0.25, nzero, -1.0, nzero, nzero),
        (0.5, 1.0, pzero, pzero, pzero),   // tie to even -> +0.0
        (-0.5, nzero, -1.0, nzero, nzero), // tie to even -> -0.0
        (1.5, 2.0, 1.0, 1.0, 2.0),         // tie to even -> 2.0
        (-1.5, -1.0, -2.0, -1.0, -2.0),    // tie to even -> -2.0
        (2.5, 3.0, 2.0, 2.0, 2.0),         // tie to even -> 2.0
        (-2.5, -2.0, -3.0, -2.0, -2.0),    // tie to even -> -2.0
        (3.5, 4.0, 3.0, 3.0, 4.0),         // tie to even -> 4.0
        (-3.5, -3.0, -4.0, -3.0, -4.0),    // tie to even -> -4.0
        (4.5, 5.0, 4.0, 4.0, 4.0),
        (-4.5, -4.0, -5.0, -4.0, -4.0),
        (0.75, 1.0, pzero, pzero, 1.0),
        (-0.75, nzero, -1.0, nzero, -1.0),
        (8388607.5, 8388608.0, 8388607.0, 8388607.0, 8388608.0),
        (-8388607.5, -8388607.0, -8388608.0, -8388607.0, -8388608.0),
        (8388608.0, 8388608.0, 8388608.0, 8388608.0, 8388608.0),
        // ULP neighbors around 0.5 and 1.5 plus subnormals
        (f32::from_bits(0x3eff_ffff), 1.0, pzero, pzero, pzero),
        (f32::from_bits(0x3f00_0001), 1.0, pzero, pzero, 1.0),
        (f32::from_bits(0xbeff_ffff), nzero, -1.0, nzero, nzero),
        (f32::from_bits(0xbf00_0001), nzero, -1.0, nzero, -1.0),
        (subnormal, 1.0, pzero, pzero, pzero),
        (-subnormal, nzero, -1.0, nzero, nzero),
    ];
    for &(x, exp_ceil, exp_floor, exp_trunc, exp_nearest) in round_cases {
        let xb = x.to_bits();
        log.assert_f32_bits(
            &format!("f32_ceil(0x{xb:08x})"),
            vm.call_ok("f32_ceil", x),
            exp_ceil.to_bits(),
        );
        log.assert_f32_bits(
            &format!("f32_floor(0x{xb:08x})"),
            vm.call_ok("f32_floor", x),
            exp_floor.to_bits(),
        );
        log.assert_f32_bits(
            &format!("f32_trunc(0x{xb:08x})"),
            vm.call_ok("f32_trunc", x),
            exp_trunc.to_bits(),
        );
        log.assert_f32_bits(
            &format!("f32_nearest(0x{xb:08x})"),
            vm.call_ok("f32_nearest", x),
            exp_nearest.to_bits(),
        );
    }
    for &op in &["f32_ceil", "f32_floor", "f32_trunc", "f32_nearest"] {
        log.assert_f32_nan(&format!("{op}(qnan)"), vm.call_ok(op, qnan), false);
    }

    // min / max: signed zero and NaN propagation (Wasm spec!)
    let minmax_cases: &[(f32, f32, u32, u32)] = &[
        (pzero, nzero, nzero.to_bits(), pzero.to_bits()),
        (nzero, pzero, nzero.to_bits(), pzero.to_bits()),
        (nzero, nzero, nzero.to_bits(), nzero.to_bits()),
        (pzero, pzero, pzero.to_bits(), pzero.to_bits()),
        (-1.0, 1.0, (-1.0f32).to_bits(), 1.0f32.to_bits()),
        (ninf, pinf, ninf.to_bits(), pinf.to_bits()),
        (subnormal, pzero, pzero.to_bits(), subnormal.to_bits()),
        (-subnormal, nzero, (-subnormal).to_bits(), nzero.to_bits()),
    ];
    for &(a, b, exp_min, exp_max) in minmax_cases {
        log.assert_f32_bits(
            &format!("f32_min(0x{:08x},0x{:08x})", a.to_bits(), b.to_bits()),
            vm.call_ok("f32_min", (a, b)),
            exp_min,
        );
        log.assert_f32_bits(
            &format!("f32_max(0x{:08x},0x{:08x})", a.to_bits(), b.to_bits()),
            vm.call_ok("f32_max", (a, b)),
            exp_max,
        );
    }
    for &(a, b) in &[
        (qnan, 1.0f32),
        (1.0, qnan),
        (qnan, pinf),
        (ninf, qnan),
        (qnan, nzero),
        (qnan, qnan),
    ] {
        log.assert_f32_nan(
            &format!("f32_min(0x{:08x},0x{:08x})", a.to_bits(), b.to_bits()),
            vm.call_ok("f32_min", (a, b)),
            false,
        );
        log.assert_f32_nan(
            &format!("f32_max(0x{:08x},0x{:08x})", a.to_bits(), b.to_bits()),
            vm.call_ok("f32_max", (a, b)),
            false,
        );
    }

    // Comparisons
    let cmp_vals = [ninf, -1.5f32, nzero, pzero, subnormal, 1.5, pinf, qnan];
    for &a in &cmp_vals {
        for &b in &cmp_vals {
            let eq: i32 = vm.call_ok("f32_eq", (a, b));
            let ne: i32 = vm.call_ok("f32_ne", (a, b));
            let lt: i32 = vm.call_ok("f32_lt", (a, b));
            let le: i32 = vm.call_ok("f32_le", (a, b));
            let gt: i32 = vm.call_ok("f32_gt", (a, b));
            let ge: i32 = vm.call_ok("f32_ge", (a, b));
            assert_eq!(eq, i32::from(a == b));
            assert_eq!(ne, i32::from(a != b));
            assert_eq!(lt, i32::from(a < b));
            assert_eq!(le, i32::from(a <= b));
            assert_eq!(gt, i32::from(a > b));
            assert_eq!(ge, i32::from(a >= b));
            let mask = eq | (ne << 1) | (lt << 2) | (le << 3) | (gt << 4) | (ge << 5);
            log.assert_i32(
                &format!("f32_cmp6(0x{:08x},0x{:08x})", a.to_bits(), b.to_bits()),
                mask,
                mask,
            );
        }
    }

    log.finish()
}

pub fn run_f64_spec() -> usize {
    let mut log = SpecLog::new("f64_spec");
    let mut vm = WasmRunner::instantiate(&build_float_module());

    let pzero = 0.0f64;
    let nzero = -0.0f64;
    let pinf = f64::INFINITY;
    let ninf = f64::NEG_INFINITY;
    let qnan = f64::from_bits(0x7ff8_0000_0000_0000);
    let subnormal = f64::from_bits(0x0000_0000_0000_0001);

    let arith: &[(&str, f64, f64, u64)] = &[
        ("f64_add", pzero, pzero, pzero.to_bits()),
        ("f64_add", nzero, nzero, nzero.to_bits()),
        ("f64_add", nzero, pzero, pzero.to_bits()),
        ("f64_add", pzero, nzero, pzero.to_bits()),
        ("f64_add", 2.25, -2.25, pzero.to_bits()),
        ("f64_add", subnormal, subnormal, 0x0000_0000_0000_0002),
        ("f64_add", f64::MAX, f64::MAX, pinf.to_bits()),
        ("f64_sub", nzero, pzero, nzero.to_bits()),
        ("f64_sub", pzero, nzero, pzero.to_bits()),
        ("f64_sub", nzero, nzero, pzero.to_bits()),
        ("f64_mul", -1.0, pzero, nzero.to_bits()),
        ("f64_mul", -1.0, nzero, pzero.to_bits()),
        ("f64_mul", f64::MIN_POSITIVE, 0.5, 0x0008_0000_0000_0000), // subnormal!
        ("f64_div", 1.0, pzero, pinf.to_bits()),
        ("f64_div", 1.0, nzero, ninf.to_bits()),
        ("f64_div", -1.0, pzero, ninf.to_bits()),
        ("f64_div", -1.0, nzero, pinf.to_bits()),
        ("f64_div", 1.0, pinf, pzero.to_bits()),
        ("f64_div", 1.0, ninf, nzero.to_bits()),
        ("f64_div", 355.0, 113.0, (355.0f64 / 113.0f64).to_bits()),
    ];
    for &(op, a, b, exp) in arith {
        let got: f64 = vm.call_ok(op, (a, b));
        log.assert_f64_bits(
            &format!("{op}(0x{:016x},0x{:016x})", a.to_bits(), b.to_bits()),
            got,
            exp,
        );
    }

    for &(op, a, b) in &[
        ("f64_add", pinf, ninf),
        ("f64_sub", pinf, pinf),
        ("f64_mul", pzero, pinf),
        ("f64_div", pzero, pzero),
        ("f64_div", pinf, ninf),
        ("f64_add", qnan, 1.0),
    ] {
        let got: f64 = vm.call_ok(op, (a, b));
        log.assert_f64_nan(
            &format!("{op}(0x{:016x},0x{:016x})", a.to_bits(), b.to_bits()),
            got,
            false,
        );
    }

    // sqrt
    for &(x, exp) in &[
        (pzero, pzero.to_bits()),
        (nzero, nzero.to_bits()),
        (9.0, 3.0f64.to_bits()),
        (2.0, 2.0f64.sqrt().to_bits()),
        (pinf, pinf.to_bits()),
    ] {
        log.assert_f64_bits(
            &format!("f64_sqrt(0x{:016x})", x.to_bits()),
            vm.call_ok("f64_sqrt", x),
            exp,
        );
    }
    for &x in &[-1.0f64, ninf, qnan] {
        log.assert_f64_nan(
            &format!("f64_sqrt(0x{:016x})", x.to_bits()),
            vm.call_ok("f64_sqrt", x),
            false,
        );
    }

    // abs, neg, copysign
    for &x in &[pzero, nzero, 3.25, -3.25, subnormal, -subnormal, pinf, ninf] {
        let xb = x.to_bits();
        log.assert_f64_bits(
            &format!("f64_abs(0x{xb:016x})"),
            vm.call_ok("f64_abs", x),
            xb & 0x7fff_ffff_ffff_ffff,
        );
        log.assert_f64_bits(
            &format!("f64_neg(0x{xb:016x})"),
            vm.call_ok("f64_neg", x),
            xb ^ 0x8000_0000_0000_0000,
        );
        for &y in &[pzero, nzero, 1.0, -1.0, pinf, ninf] {
            let yb = y.to_bits();
            let expected = (xb & 0x7fff_ffff_ffff_ffff) | (yb & 0x8000_0000_0000_0000);
            log.assert_f64_bits(
                &format!("f64_copysign(0x{xb:016x},0x{yb:016x})"),
                vm.call_ok("f64_copysign", (x, y)),
                expected,
            );
        }
    }

    // Rounding: ceil, floor, trunc, nearest (ties-to-even!)
    let round_cases: &[(f64, f64, f64, f64, f64)] = &[
        (pzero, pzero, pzero, pzero, pzero),
        (nzero, nzero, nzero, nzero, nzero),
        (pinf, pinf, pinf, pinf, pinf),
        (ninf, ninf, ninf, ninf, ninf),
        (0.25, 1.0, pzero, pzero, pzero),
        (-0.25, nzero, -1.0, nzero, nzero),
        (0.5, 1.0, pzero, pzero, pzero),
        (-0.5, nzero, -1.0, nzero, nzero),
        (1.5, 2.0, 1.0, 1.0, 2.0),
        (-1.5, -1.0, -2.0, -1.0, -2.0),
        (2.5, 3.0, 2.0, 2.0, 2.0),
        (-2.5, -2.0, -3.0, -2.0, -2.0),
        (3.5, 4.0, 3.0, 3.0, 4.0),
        (-3.5, -3.0, -4.0, -3.0, -4.0),
        (
            4503599627370495.5,
            4503599627370496.0,
            4503599627370495.0,
            4503599627370495.0,
            4503599627370496.0,
        ),
        (
            -4503599627370495.5,
            -4503599627370495.0,
            -4503599627370496.0,
            -4503599627370495.0,
            -4503599627370496.0,
        ),
        (
            4503599627370496.0,
            4503599627370496.0,
            4503599627370496.0,
            4503599627370496.0,
            4503599627370496.0,
        ),
        // ULP neighbors around 0.5 and subnormals
        (
            f64::from_bits(0x3fdf_ffff_ffff_ffff),
            1.0,
            pzero,
            pzero,
            pzero,
        ),
        (
            f64::from_bits(0x3fe0_0000_0000_0001),
            1.0,
            pzero,
            pzero,
            1.0,
        ),
        (
            f64::from_bits(0xbfdf_ffff_ffff_ffff),
            nzero,
            -1.0,
            nzero,
            nzero,
        ),
        (
            f64::from_bits(0xbfe0_0000_0000_0001),
            nzero,
            -1.0,
            nzero,
            -1.0,
        ),
        (subnormal, 1.0, pzero, pzero, pzero),
        (-subnormal, nzero, -1.0, nzero, nzero),
    ];
    for &(x, exp_ceil, exp_floor, exp_trunc, exp_nearest) in round_cases {
        let xb = x.to_bits();
        log.assert_f64_bits(
            &format!("f64_ceil(0x{xb:016x})"),
            vm.call_ok("f64_ceil", x),
            exp_ceil.to_bits(),
        );
        log.assert_f64_bits(
            &format!("f64_floor(0x{xb:016x})"),
            vm.call_ok("f64_floor", x),
            exp_floor.to_bits(),
        );
        log.assert_f64_bits(
            &format!("f64_trunc(0x{xb:016x})"),
            vm.call_ok("f64_trunc", x),
            exp_trunc.to_bits(),
        );
        log.assert_f64_bits(
            &format!("f64_nearest(0x{xb:016x})"),
            vm.call_ok("f64_nearest", x),
            exp_nearest.to_bits(),
        );
    }
    for &op in &["f64_ceil", "f64_floor", "f64_trunc", "f64_nearest"] {
        log.assert_f64_nan(&format!("{op}(qnan)"), vm.call_ok(op, qnan), false);
    }

    // min / max: signed zero and NaN propagation
    let minmax_cases: &[(f64, f64, u64, u64)] = &[
        (pzero, nzero, nzero.to_bits(), pzero.to_bits()),
        (nzero, pzero, nzero.to_bits(), pzero.to_bits()),
        (nzero, nzero, nzero.to_bits(), nzero.to_bits()),
        (pzero, pzero, pzero.to_bits(), pzero.to_bits()),
        (-1.0, 1.0, (-1.0f64).to_bits(), 1.0f64.to_bits()),
        (ninf, pinf, ninf.to_bits(), pinf.to_bits()),
        (subnormal, pzero, pzero.to_bits(), subnormal.to_bits()),
        (-subnormal, nzero, (-subnormal).to_bits(), nzero.to_bits()),
    ];
    for &(a, b, exp_min, exp_max) in minmax_cases {
        log.assert_f64_bits(
            &format!("f64_min(0x{:016x},0x{:016x})", a.to_bits(), b.to_bits()),
            vm.call_ok("f64_min", (a, b)),
            exp_min,
        );
        log.assert_f64_bits(
            &format!("f64_max(0x{:016x},0x{:016x})", a.to_bits(), b.to_bits()),
            vm.call_ok("f64_max", (a, b)),
            exp_max,
        );
    }
    for &(a, b) in &[
        (qnan, 1.0f64),
        (1.0, qnan),
        (qnan, pinf),
        (ninf, qnan),
        (qnan, nzero),
        (qnan, qnan),
    ] {
        log.assert_f64_nan(
            &format!("f64_min(0x{:016x},0x{:016x})", a.to_bits(), b.to_bits()),
            vm.call_ok("f64_min", (a, b)),
            false,
        );
        log.assert_f64_nan(
            &format!("f64_max(0x{:016x},0x{:016x})", a.to_bits(), b.to_bits()),
            vm.call_ok("f64_max", (a, b)),
            false,
        );
    }

    // Comparisons
    let cmp_vals = [ninf, -3.5f64, nzero, pzero, subnormal, 3.5, pinf, qnan];
    for &a in &cmp_vals {
        for &b in &cmp_vals {
            let eq: i32 = vm.call_ok("f64_eq", (a, b));
            let ne: i32 = vm.call_ok("f64_ne", (a, b));
            let lt: i32 = vm.call_ok("f64_lt", (a, b));
            let le: i32 = vm.call_ok("f64_le", (a, b));
            let gt: i32 = vm.call_ok("f64_gt", (a, b));
            let ge: i32 = vm.call_ok("f64_ge", (a, b));
            assert_eq!(eq, i32::from(a == b));
            assert_eq!(ne, i32::from(a != b));
            assert_eq!(lt, i32::from(a < b));
            assert_eq!(le, i32::from(a <= b));
            assert_eq!(gt, i32::from(a > b));
            assert_eq!(ge, i32::from(a >= b));
            let mask = eq | (ne << 1) | (lt << 2) | (le << 3) | (gt << 4) | (ge << 5);
            log.assert_i32(
                &format!("f64_cmp6(0x{:016x},0x{:016x})", a.to_bits(), b.to_bits()),
                mask,
                mask,
            );
        }
    }

    log.finish()
}

pub fn run_float_conversions_and_reinterpret() -> usize {
    let mut log = SpecLog::new("float_conv");
    let mut vm = WasmRunner::instantiate(&build_float_module());

    // Int -> Float conversions (including IEEE-754 rounding tie boundaries!)
    for &x in &[
        0i32,
        1,
        -1,
        0x00ff_ffff,
        0x0100_0001,
        i32::MIN,
        i32::MAX,
        -16777217,
    ] {
        log.assert_f32_bits(
            &format!("f32_convert_i32_s({x})"),
            vm.call_ok("f32_convert_i32_s", x),
            (x as f32).to_bits(),
        );
        log.assert_f32_bits(
            &format!("f32_convert_i32_u(0x{:08x})", x as u32),
            vm.call_ok("f32_convert_i32_u", x),
            ((x as u32) as f32).to_bits(),
        );
        log.assert_f64_bits(
            &format!("f64_convert_i32_s({x})"),
            vm.call_ok("f64_convert_i32_s", x),
            f64::from(x).to_bits(),
        );
        log.assert_f64_bits(
            &format!("f64_convert_i32_u(0x{:08x})", x as u32),
            vm.call_ok("f64_convert_i32_u", x),
            f64::from(x as u32).to_bits(),
        );
    }

    let i64_conv_vals: &[i64] = &[
        0,
        1,
        -1,
        (1i64 << 24) + 1,
        (1i64 << 24) + 3,
        (1i64 << 53) + 1,
        (1i64 << 53) + 2,
        (1i64 << 53) + 3,
        -((1i64 << 53) + 1),
        -((1i64 << 53) + 3),
        i64::MIN,
        i64::MIN + 1,
        i64::MAX - 1,
        i64::MAX,
    ];
    for &x in i64_conv_vals {
        log.assert_f32_bits(
            &format!("f32_convert_i64_s(0x{:016x})", x as u64),
            vm.call_ok("f32_convert_i64_s", x),
            (x as f32).to_bits(),
        );
        log.assert_f32_bits(
            &format!("f32_convert_i64_u(0x{:016x})", x as u64),
            vm.call_ok("f32_convert_i64_u", x),
            ((x as u64) as f32).to_bits(),
        );
        log.assert_f64_bits(
            &format!("f64_convert_i64_s(0x{:016x})", x as u64),
            vm.call_ok("f64_convert_i64_s", x),
            (x as f64).to_bits(),
        );
        log.assert_f64_bits(
            &format!("f64_convert_i64_u(0x{:016x})", x as u64),
            vm.call_ok("f64_convert_i64_u", x),
            ((x as u64) as f64).to_bits(),
        );
    }

    // Trapping truncations: valid boundary values + Overflow traps + NaN traps
    for &(x, exp) in &[
        (0.0f32, 0i32),
        (-0.0, 0),
        (1.9, 1),
        (-1.9, -1),
        (-2147483648.0, i32::MIN),
        (2147483520.0, 2147483520), // largest f32 < 2^31
    ] {
        log.assert_i32(
            &format!("i32_trunc_f32_s({x})"),
            vm.call_ok("i32_trunc_f32_s", x),
            exp,
        );
    }
    for &(x, trap) in &[
        (2147483648.0f32, TrapCode::IntegerOverflow),
        (-2147483904.0, TrapCode::IntegerOverflow),
        (f32::INFINITY, TrapCode::IntegerOverflow),
        (f32::NEG_INFINITY, TrapCode::IntegerOverflow),
        (f32::NAN, TrapCode::BadConversionToInteger),
    ] {
        log.assert_trap(
            &format!("i32_trunc_f32_s(0x{:08x})", x.to_bits()),
            vm.call::<f32, i32>("i32_trunc_f32_s", x),
            trap,
        );
    }

    for &(x, exp) in &[
        (0.0f32, 0u32),
        (-0.0, 0),
        (-0.99999994, 0),
        (4294967040.0, 4294967040), // largest f32 < 2^32
    ] {
        log.assert_i32(
            &format!("i32_trunc_f32_u({x})"),
            vm.call_ok("i32_trunc_f32_u", x),
            exp as i32,
        );
    }
    for &(x, trap) in &[
        (-1.0f32, TrapCode::IntegerOverflow),
        (4294967296.0, TrapCode::IntegerOverflow),
        (f32::INFINITY, TrapCode::IntegerOverflow),
        (f32::NEG_INFINITY, TrapCode::IntegerOverflow),
        (f32::NAN, TrapCode::BadConversionToInteger),
    ] {
        log.assert_trap(
            &format!("i32_trunc_f32_u(0x{:08x})", x.to_bits()),
            vm.call::<f32, i32>("i32_trunc_f32_u", x),
            trap,
        );
    }

    for &(x, exp) in &[
        (0.0f64, 0i32),
        (-0.0, 0),
        (-2147483648.0, i32::MIN),
        (-2147483648.9999, i32::MIN),
        (2147483647.9999, i32::MAX),
    ] {
        log.assert_i32(
            &format!("i32_trunc_f64_s({x})"),
            vm.call_ok("i32_trunc_f64_s", x),
            exp,
        );
    }
    for &(x, trap) in &[
        (2147483648.0f64, TrapCode::IntegerOverflow),
        (-2147483649.0, TrapCode::IntegerOverflow),
        (f64::INFINITY, TrapCode::IntegerOverflow),
        (f64::NEG_INFINITY, TrapCode::IntegerOverflow),
        (f64::NAN, TrapCode::BadConversionToInteger),
    ] {
        log.assert_trap(
            &format!("i32_trunc_f64_s(0x{:016x})", x.to_bits()),
            vm.call::<f64, i32>("i32_trunc_f64_s", x),
            trap,
        );
    }

    for &(x, exp) in &[
        (0.0f64, 0u32),
        (-0.999999999, 0),
        (4294967295.9999, u32::MAX),
    ] {
        log.assert_i32(
            &format!("i32_trunc_f64_u({x})"),
            vm.call_ok("i32_trunc_f64_u", x),
            exp as i32,
        );
    }
    for &(x, trap) in &[
        (-1.0f64, TrapCode::IntegerOverflow),
        (4294967296.0, TrapCode::IntegerOverflow),
        (f64::INFINITY, TrapCode::IntegerOverflow),
        (f64::NEG_INFINITY, TrapCode::IntegerOverflow),
        (f64::NAN, TrapCode::BadConversionToInteger),
    ] {
        log.assert_trap(
            &format!("i32_trunc_f64_u(0x{:016x})", x.to_bits()),
            vm.call::<f64, i32>("i32_trunc_f64_u", x),
            trap,
        );
    }

    // i64 truncations (f32 & f64, signed & unsigned)
    for &(x, exp) in &[
        (0.0f32, 0i64),
        (-0.0, 0),
        (-9223372036854775808.0, i64::MIN),
        (9223371487098961920.0, 9223371487098961920), // largest f32 < 2^63
    ] {
        log.assert_i64(
            &format!("i64_trunc_f32_s(0x{:08x})", x.to_bits()),
            vm.call_ok("i64_trunc_f32_s", x),
            exp,
        );
    }
    for &(x, trap) in &[
        (9223372036854775808.0f32, TrapCode::IntegerOverflow),
        (-9223373136366403584.0, TrapCode::IntegerOverflow),
        (f32::INFINITY, TrapCode::IntegerOverflow),
        (f32::NEG_INFINITY, TrapCode::IntegerOverflow),
        (f32::NAN, TrapCode::BadConversionToInteger),
    ] {
        log.assert_trap(
            &format!("i64_trunc_f32_s(0x{:08x})", x.to_bits()),
            vm.call::<f32, i64>("i64_trunc_f32_s", x),
            trap,
        );
    }

    for &(x, exp) in &[
        (0.0f32, 0u64),
        (-0.9999, 0),
        (18446742974197923840.0, 18446742974197923840), // largest f32 < 2^64
    ] {
        log.assert_i64(
            &format!("i64_trunc_f32_u(0x{:08x})", x.to_bits()),
            vm.call_ok("i64_trunc_f32_u", x),
            exp as i64,
        );
    }
    for &(x, trap) in &[
        (-1.0f32, TrapCode::IntegerOverflow),
        (18446744073709551616.0, TrapCode::IntegerOverflow),
        (f32::INFINITY, TrapCode::IntegerOverflow),
        (f32::NAN, TrapCode::BadConversionToInteger),
    ] {
        log.assert_trap(
            &format!("i64_trunc_f32_u(0x{:08x})", x.to_bits()),
            vm.call::<f32, i64>("i64_trunc_f32_u", x),
            trap,
        );
    }

    for &(x, exp) in &[
        (0.0f64, 0i64),
        (-0.0, 0),
        (-9223372036854775808.0, i64::MIN),
        (9223372036854774784.0, 9223372036854774784), // largest f64 < 2^63
    ] {
        log.assert_i64(
            &format!("i64_trunc_f64_s(0x{:016x})", x.to_bits()),
            vm.call_ok("i64_trunc_f64_s", x),
            exp,
        );
    }
    for &(x, trap) in &[
        (9223372036854775808.0f64, TrapCode::IntegerOverflow),
        (-9223372036854777856.0, TrapCode::IntegerOverflow),
        (f64::INFINITY, TrapCode::IntegerOverflow),
        (f64::NEG_INFINITY, TrapCode::IntegerOverflow),
        (f64::NAN, TrapCode::BadConversionToInteger),
    ] {
        log.assert_trap(
            &format!("i64_trunc_f64_s(0x{:016x})", x.to_bits()),
            vm.call::<f64, i64>("i64_trunc_f64_s", x),
            trap,
        );
    }

    for &(x, exp) in &[
        (0.0f64, 0u64),
        (-0.9999999, 0),
        (18446744073709549568.0, 18446744073709549568), // largest f64 < 2^64
    ] {
        log.assert_i64(
            &format!("i64_trunc_f64_u(0x{:016x})", x.to_bits()),
            vm.call_ok("i64_trunc_f64_u", x),
            exp as i64,
        );
    }
    for &(x, trap) in &[
        (-1.0f64, TrapCode::IntegerOverflow),
        (18446744073709551616.0, TrapCode::IntegerOverflow),
        (f64::INFINITY, TrapCode::IntegerOverflow),
        (f64::NAN, TrapCode::BadConversionToInteger),
    ] {
        log.assert_trap(
            &format!("i64_trunc_f64_u(0x{:016x})", x.to_bits()),
            vm.call::<f64, i64>("i64_trunc_f64_u", x),
            trap,
        );
    }

    // Saturating truncations (trunc_sat)
    let f32_sat_inputs = [
        f32::NAN,
        f32::NEG_INFINITY,
        -1e30f32,
        -1.5,
        -0.5,
        -0.0,
        0.0,
        42.9,
        1e30,
        f32::INFINITY,
    ];
    for &x in &f32_sat_inputs {
        let xb = x.to_bits();
        log.assert_i32(
            &format!("i32_trunc_sat_f32_s(0x{xb:08x})"),
            vm.call_ok("i32_trunc_sat_f32_s", x),
            x as i32,
        );
        log.assert_i32(
            &format!("i32_trunc_sat_f32_u(0x{xb:08x})"),
            vm.call_ok("i32_trunc_sat_f32_u", x),
            (x as u32) as i32,
        );
        log.assert_i64(
            &format!("i64_trunc_sat_f32_s(0x{xb:08x})"),
            vm.call_ok("i64_trunc_sat_f32_s", x),
            x as i64,
        );
        log.assert_i64(
            &format!("i64_trunc_sat_f32_u(0x{xb:08x})"),
            vm.call_ok("i64_trunc_sat_f32_u", x),
            (x as u64) as i64,
        );
    }

    let f64_sat_inputs = [
        f64::NAN,
        f64::NEG_INFINITY,
        -1e100f64,
        -1.5,
        -0.5,
        -0.0,
        0.0,
        42.9,
        1e100,
        f64::INFINITY,
    ];
    for &x in &f64_sat_inputs {
        let xb = x.to_bits();
        log.assert_i32(
            &format!("i32_trunc_sat_f64_s(0x{xb:016x})"),
            vm.call_ok("i32_trunc_sat_f64_s", x),
            x as i32,
        );
        log.assert_i32(
            &format!("i32_trunc_sat_f64_u(0x{xb:016x})"),
            vm.call_ok("i32_trunc_sat_f64_u", x),
            (x as u32) as i32,
        );
        log.assert_i64(
            &format!("i64_trunc_sat_f64_s(0x{xb:016x})"),
            vm.call_ok("i64_trunc_sat_f64_s", x),
            x as i64,
        );
        log.assert_i64(
            &format!("i64_trunc_sat_f64_u(0x{xb:016x})"),
            vm.call_ok("i64_trunc_sat_f64_u", x),
            (x as u64) as i64,
        );
    }

    // demote_f64 & promote_f32
    for &x in &[
        0.0f64,
        -0.0,
        1.0,
        -1.5,
        f64::from(f32::MIN_POSITIVE),
        f64::from(f32::from_bits(0x0000_0001)),
        1e-45,      // underflows to f32 subnormal
        1e-50,      // underflows to +0.0
        -1e-50,     // underflows to -0.0
        1e40,       // overflows to +Inf
        -1e40,      // overflows to -Inf
        16777217.0, // halfway rounding to even -> 16777216.0
        16777219.0, // halfway rounding to even -> 16777220.0
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        log.assert_f32_bits(
            &format!("f32_demote_f64(0x{:016x})", x.to_bits()),
            vm.call_ok("f32_demote_f64", x),
            (x as f32).to_bits(),
        );
    }
    log.assert_f32_nan(
        "f32_demote_f64(nan)",
        vm.call_ok("f32_demote_f64", f64::NAN),
        false,
    );

    for &x in &[
        0.0f32,
        -0.0,
        1.0,
        -3.25,
        f32::MIN_POSITIVE,
        f32::from_bits(0x0000_0001),
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        log.assert_f64_bits(
            &format!("f64_promote_f32(0x{:08x})", x.to_bits()),
            vm.call_ok("f64_promote_f32", x),
            f64::from(x).to_bits(),
        );
    }
    log.assert_f64_nan(
        "f64_promote_f32(nan)",
        vm.call_ok("f64_promote_f32", f32::NAN),
        false,
    );

    // Reinterpret exact bit-pattern roundtrips (finite, signed zero, subnormal, Inf, canonical NaN)
    for &bits in &[
        0x0000_0000u32,
        0x8000_0000,
        0x0000_0001,
        0x8000_0001,
        0x007f_ffff,
        0x0080_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x4049_0fdb,
        0x7f7f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000, // canonical qNaN
    ] {
        let f: f32 = vm.call_ok("f32_reinterpret_i32", bits as i32);
        log.assert_f32_bits(&format!("f32_reinterpret_i32(0x{bits:08x})"), f, bits);
        let back: i32 = vm.call_ok("i32_reinterpret_f32", f);
        log.assert_i32(
            &format!("i32_reinterpret_f32(0x{bits:08x})"),
            back,
            bits as i32,
        );
        let rt: i32 = vm.call_ok("rt_f32_via_i32", bits as i32);
        log.assert_i32(&format!("rt_f32_via_i32(0x{bits:08x})"), rt, bits as i32);
    }

    for &bits in &[
        0x0000_0000_0000_0000u64,
        0x8000_0000_0000_0000,
        0x0000_0000_0000_0001,
        0x8000_0000_0000_0001,
        0x000f_ffff_ffff_ffff,
        0x0010_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0xbff0_0000_0000_0000,
        0x4009_21fb_5444_2d18,
        0x7fef_ffff_ffff_ffff,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_0000, // canonical qNaN
    ] {
        let f: f64 = vm.call_ok("f64_reinterpret_i64", bits as i64);
        log.assert_f64_bits(&format!("f64_reinterpret_i64(0x{bits:016x})"), f, bits);
        let back: i64 = vm.call_ok("i64_reinterpret_f64", f);
        log.assert_i64(
            &format!("i64_reinterpret_f64(0x{bits:016x})"),
            back,
            bits as i64,
        );
        let rt: i64 = vm.call_ok("rt_f64_via_i64", bits as i64);
        log.assert_i64(&format!("rt_f64_via_i64(0x{bits:016x})"), rt, bits as i64);
    }

    // Pure in-Wasm reinterpret roundtrips for non-canonical NaN bit payloads:
    // Because `wasmi`'s register file stores `UntypedVal(u64)` and reinterpret is a no-op
    // on the untyped bits, verify exact payload preservation even for custom NaN payloads!
    for &bits in &[0x7fc0_1234u32, 0xffc0_5678, 0x7f80_0001] {
        let rt: i32 = vm.call_ok("rt_f32_via_i32", bits as i32);
        log.assert_i32(
            &format!("rt_f32_nan_payload(0x{bits:08x})"),
            rt,
            bits as i32,
        );
    }
    for &bits in &[
        0x7ff8_1234_5678_9abcu64,
        0xfff8_dead_beef_cafe,
        0x7ff0_0000_0000_0001,
    ] {
        let rt: i64 = vm.call_ok("rt_f64_via_i64", bits as i64);
        log.assert_i64(
            &format!("rt_f64_nan_payload(0x{bits:016x})"),
            rt,
            bits as i64,
        );
    }

    log.finish()
}
