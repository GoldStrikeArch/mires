#![forbid(unsafe_code)]

use wasm_encoder::{Instruction as I, ValType};
use wasmi::TrapCode;

use crate::harness::{ModuleBuilder, SpecLog, WasmRunner};

fn build_i32_module() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let i32t = ValType::I32;

    // Arithmetic
    m.add_binary_op("add", i32t, i32t, I::I32Add);
    m.add_binary_op("sub", i32t, i32t, I::I32Sub);
    m.add_binary_op("mul", i32t, i32t, I::I32Mul);
    m.add_binary_op("div_s", i32t, i32t, I::I32DivS);
    m.add_binary_op("div_u", i32t, i32t, I::I32DivU);
    m.add_binary_op("rem_s", i32t, i32t, I::I32RemS);
    m.add_binary_op("rem_u", i32t, i32t, I::I32RemU);

    // Bitwise & shifts & rotates
    m.add_binary_op("and", i32t, i32t, I::I32And);
    m.add_binary_op("or", i32t, i32t, I::I32Or);
    m.add_binary_op("xor", i32t, i32t, I::I32Xor);
    m.add_binary_op("shl", i32t, i32t, I::I32Shl);
    m.add_binary_op("shr_s", i32t, i32t, I::I32ShrS);
    m.add_binary_op("shr_u", i32t, i32t, I::I32ShrU);
    m.add_binary_op("rotl", i32t, i32t, I::I32Rotl);
    m.add_binary_op("rotr", i32t, i32t, I::I32Rotr);

    // Unary bit counts & sign-extensions
    m.add_unary_op("clz", i32t, i32t, I::I32Clz);
    m.add_unary_op("ctz", i32t, i32t, I::I32Ctz);
    m.add_unary_op("popcnt", i32t, i32t, I::I32Popcnt);
    m.add_unary_op("eqz", i32t, i32t, I::I32Eqz);
    m.add_unary_op("extend8_s", i32t, i32t, I::I32Extend8S);
    m.add_unary_op("extend16_s", i32t, i32t, I::I32Extend16S);

    // Comparisons
    m.add_binary_op("eq", i32t, i32t, I::I32Eq);
    m.add_binary_op("ne", i32t, i32t, I::I32Ne);
    m.add_binary_op("lt_s", i32t, i32t, I::I32LtS);
    m.add_binary_op("lt_u", i32t, i32t, I::I32LtU);
    m.add_binary_op("le_s", i32t, i32t, I::I32LeS);
    m.add_binary_op("le_u", i32t, i32t, I::I32LeU);
    m.add_binary_op("gt_s", i32t, i32t, I::I32GtS);
    m.add_binary_op("gt_u", i32t, i32t, I::I32GtU);
    m.add_binary_op("ge_s", i32t, i32t, I::I32GeS);
    m.add_binary_op("ge_u", i32t, i32t, I::I32GeU);

    m.finish()
}

pub fn run_i32_arithmetic_and_traps() -> usize {
    let mut log = SpecLog::new("i32_arith");
    let mut vm = WasmRunner::instantiate(&build_i32_module());

    let add_cases: &[(i32, i32)] = &[
        (0, 0),
        (1, 1),
        (1, 0),
        (-1, -1),
        (-1, 1),
        (i32::MAX, 1),
        (i32::MIN, -1),
        (i32::MIN, i32::MIN),
        (0x3fff_ffff, 1),
        (0x7fff_ffff, 0x7fff_ffff),
        (0x1234_5678, 0x6789_abcd),
    ];
    for &(a, b) in add_cases {
        let got: i32 = vm.call_ok("add", (a, b));
        log.assert_i32(&format!("add({a},{b})"), got, a.wrapping_add(b));
    }

    let sub_cases: &[(i32, i32)] = &[
        (0, 0),
        (1, 1),
        (0, 1),
        (-1, -1),
        (i32::MIN, 1),
        (i32::MAX, -1),
        (i32::MIN, i32::MAX),
        (i32::MAX, i32::MIN),
        (0x3fff_ffff, -1),
    ];
    for &(a, b) in sub_cases {
        let got: i32 = vm.call_ok("sub", (a, b));
        log.assert_i32(&format!("sub({a},{b})"), got, a.wrapping_sub(b));
    }

    let mul_cases: &[(i32, i32)] = &[
        (0, 0),
        (1, 1),
        (-1, -1),
        (0x1000_0000, 4096),
        (i32::MIN, 0),
        (i32::MIN, -1),
        (i32::MAX, -1),
        (0x7fff_ffff, 0x7fff_ffff),
        (0x0123_4567, 0x7654_3210),
        (-123456, 654321),
    ];
    for &(a, b) in mul_cases {
        let got: i32 = vm.call_ok("mul", (a, b));
        log.assert_i32(&format!("mul({a},{b})"), got, a.wrapping_mul(b));
    }

    // div_s valid + edge traps
    let div_s_cases: &[(i32, i32)] = &[
        (0, 1),
        (0, -1),
        (1, 1),
        (7, 3),
        (-7, 3),
        (7, -3),
        (-7, -3),
        (11, 5),
        (-11, 5),
        (11, -5),
        (-11, -5),
        (i32::MIN, 1),
        (i32::MIN, 2),
        (i32::MIN, -2),
        (i32::MAX, -1),
        (i32::MAX, i32::MIN),
        (i32::MIN, i32::MAX),
        (i32::MIN, i32::MIN),
    ];
    for &(a, b) in div_s_cases {
        let got: i32 = vm.call_ok("div_s", (a, b));
        log.assert_i32(&format!("div_s({a},{b})"), got, a.wrapping_div(b));
    }
    for &(a, b, trap) in &[
        (0, 0, TrapCode::IntegerDivisionByZero),
        (1, 0, TrapCode::IntegerDivisionByZero),
        (-1, 0, TrapCode::IntegerDivisionByZero),
        (i32::MIN, 0, TrapCode::IntegerDivisionByZero),
        (i32::MAX, 0, TrapCode::IntegerDivisionByZero),
        (i32::MIN, -1, TrapCode::IntegerOverflow),
    ] {
        let res = vm.call::<(i32, i32), i32>("div_s", (a, b));
        log.assert_trap(&format!("div_s({a},{b})"), res, trap);
    }

    // div_u valid + traps
    let div_u_cases: &[(u32, u32)] = &[
        (0, 1),
        (1, 1),
        (7, 3),
        (u32::MAX, 1),
        (u32::MAX, 2),
        (u32::MAX, 3),
        (0x8000_0000, 1),
        (0x8000_0000, 2),
        (0x8000_0000, u32::MAX),
        (0x8000_0000, 0x8000_0000),
        (0x8000_0001, 0x8000_0000),
        (0x7fff_ffff, 0x8000_0000),
    ];
    for &(a, b) in div_u_cases {
        let got: i32 = vm.call_ok("div_u", (a as i32, b as i32));
        log.assert_i32(&format!("div_u(0x{a:08x},0x{b:08x})"), got, (a / b) as i32);
    }
    for &a in &[0i32, 1, -1, i32::MIN, i32::MAX] {
        let res = vm.call::<(i32, i32), i32>("div_u", (a, 0));
        log.assert_trap(
            &format!("div_u({a},0)"),
            res,
            TrapCode::IntegerDivisionByZero,
        );
    }

    // rem_s valid (including i32::MIN % -1 == 0!) + traps
    let rem_s_cases: &[(i32, i32, i32)] = &[
        (0, 1, 0),
        (0, -1, 0),
        (7, 3, 1),
        (-7, 3, -1),
        (7, -3, 1),
        (-7, -3, -1),
        (i32::MIN, -1, 0),
        (i32::MIN, 1, 0),
        (i32::MIN, 2, 0),
        (i32::MIN, -2, 0),
        (i32::MIN, 3, -2),
        (i32::MIN, -3, -2),
        (i32::MAX, -1, 0),
        (i32::MAX, i32::MIN, i32::MAX),
        (i32::MIN, i32::MAX, -1),
        (i32::MIN, i32::MIN, 0),
    ];
    for &(a, b, expected) in rem_s_cases {
        let got: i32 = vm.call_ok("rem_s", (a, b));
        log.assert_i32(&format!("rem_s({a},{b})"), got, expected);
    }
    for &a in &[0i32, 1, -1, i32::MIN] {
        let res = vm.call::<(i32, i32), i32>("rem_s", (a, 0));
        log.assert_trap(
            &format!("rem_s({a},0)"),
            res,
            TrapCode::IntegerDivisionByZero,
        );
    }

    // rem_u valid + traps
    let rem_u_cases: &[(u32, u32)] = &[
        (0, 1),
        (7, 3),
        (u32::MAX, 1),
        (u32::MAX, 2),
        (u32::MAX, 3),
        (0x8000_0000, 3),
        (0x8000_0000, u32::MAX),
        (0x8000_0001, 0x8000_0000),
        (0x7fff_ffff, 0x8000_0000),
    ];
    for &(a, b) in rem_u_cases {
        let got: i32 = vm.call_ok("rem_u", (a as i32, b as i32));
        log.assert_i32(&format!("rem_u(0x{a:08x},0x{b:08x})"), got, (a % b) as i32);
    }
    for &a in &[0i32, 1, -1, i32::MIN] {
        let res = vm.call::<(i32, i32), i32>("rem_u", (a, 0));
        log.assert_trap(
            &format!("rem_u({a},0)"),
            res,
            TrapCode::IntegerDivisionByZero,
        );
    }

    log.finish()
}

pub fn run_i32_bitwise_shifts_and_counts() -> usize {
    let mut log = SpecLog::new("i32_bits");
    let mut vm = WasmRunner::instantiate(&build_i32_module());

    let bit_pairs: &[(u32, u32)] = &[
        (0, 0),
        (0, u32::MAX),
        (u32::MAX, u32::MAX),
        (0x5555_5555, 0xaaaa_aaaa),
        (0x0f0f_0f0f, 0xf0f0_f0f0),
        (0x8000_0000, 0x7fff_ffff),
        (0xdead_beef, 0xcafe_babe),
    ];
    for &(a, b) in bit_pairs {
        let ai = a as i32;
        let bi = b as i32;
        log.assert_i32(
            &format!("and(0x{a:08x},0x{b:08x})"),
            vm.call_ok("and", (ai, bi)),
            (a & b) as i32,
        );
        log.assert_i32(
            &format!("or(0x{a:08x},0x{b:08x})"),
            vm.call_ok("or", (ai, bi)),
            (a | b) as i32,
        );
        log.assert_i32(
            &format!("xor(0x{a:08x},0x{b:08x})"),
            vm.call_ok("xor", (ai, bi)),
            (a ^ b) as i32,
        );
    }

    // Shifts with mod-32 amounts (including negative, >=32, MIN, MAX)
    let shift_vals: &[i32] = &[0, 1, -1, i32::MIN, i32::MAX, 0x1234_5678, -0x1234_5678];
    let shift_amts: &[i32] = &[
        0,
        1,
        7,
        15,
        16,
        31,
        32,
        33,
        63,
        64,
        -1,
        -31,
        -32,
        i32::MIN,
        i32::MAX,
    ];
    for &v in shift_vals {
        for &s in shift_amts {
            let k = (s as u32) & 31;
            log.assert_i32(
                &format!("shl(0x{:08x},{s})", v as u32),
                vm.call_ok("shl", (v, s)),
                v.wrapping_shl(k),
            );
            log.assert_i32(
                &format!("shr_s(0x{:08x},{s})", v as u32),
                vm.call_ok("shr_s", (v, s)),
                v.wrapping_shr(k),
            );
            log.assert_i32(
                &format!("shr_u(0x{:08x},{s})", v as u32),
                vm.call_ok("shr_u", (v, s)),
                ((v as u32).wrapping_shr(k)) as i32,
            );
        }
    }

    // Rotations
    let rot_vals: &[u32] = &[0, 1, 0x8000_0000, 0x0123_4567, 0xfe00_dc00, u32::MAX];
    let rot_amts: &[i32] = &[0, 1, 4, 15, 16, 31, 32, 33, -1, -4, -31, -32];
    for &v in rot_vals {
        for &s in rot_amts {
            let k = (s as u32) & 31;
            log.assert_i32(
                &format!("rotl(0x{v:08x},{s})"),
                vm.call_ok("rotl", (v as i32, s)),
                v.rotate_left(k) as i32,
            );
            log.assert_i32(
                &format!("rotr(0x{v:08x},{s})"),
                vm.call_ok("rotr", (v as i32, s)),
                v.rotate_right(k) as i32,
            );
        }
    }

    // clz, ctz, popcnt, eqz, extend8_s, extend16_s
    let unary_vals: &[u32] = &[
        0x0000_0000,
        0x0000_0001,
        0x0000_0002,
        0x0000_007f,
        0x0000_0080,
        0x0000_00ff,
        0x0000_7fff,
        0x0000_8000,
        0x0000_ffff,
        0x0001_0000,
        0x0123_457f,
        0x0123_4580,
        0x1234_7fff,
        0x1234_8001,
        0x5555_5555,
        0xaaaa_aaaa,
        0x7fff_ffff,
        0x8000_0000,
        0x8000_0001,
        0xffff_fffe,
        0xffff_ffff,
    ];
    for &v in unary_vals {
        let vi = v as i32;
        log.assert_i32(
            &format!("clz(0x{v:08x})"),
            vm.call_ok("clz", vi),
            v.leading_zeros() as i32,
        );
        log.assert_i32(
            &format!("ctz(0x{v:08x})"),
            vm.call_ok("ctz", vi),
            v.trailing_zeros() as i32,
        );
        log.assert_i32(
            &format!("popcnt(0x{v:08x})"),
            vm.call_ok("popcnt", vi),
            v.count_ones() as i32,
        );
        log.assert_i32(
            &format!("eqz(0x{v:08x})"),
            vm.call_ok("eqz", vi),
            i32::from(v == 0),
        );
        log.assert_i32(
            &format!("extend8_s(0x{v:08x})"),
            vm.call_ok("extend8_s", vi),
            i32::from(vi as i8),
        );
        log.assert_i32(
            &format!("extend16_s(0x{v:08x})"),
            vm.call_ok("extend16_s", vi),
            i32::from(vi as i16),
        );
    }

    log.finish()
}

pub fn run_i32_comparisons() -> usize {
    let mut log = SpecLog::new("i32_cmp");
    let mut vm = WasmRunner::instantiate(&build_i32_module());

    let vals: &[i32] = &[
        0,
        1,
        -1,
        2,
        -2,
        i32::MIN,
        i32::MIN + 1,
        i32::MAX - 1,
        i32::MAX,
    ];
    for &a in vals {
        for &b in vals {
            let au = a as u32;
            let bu = b as u32;
            // Pack all 10 comparison results into one assertion digest line per (a, b)
            // after individually executing all 10 Wasm comparison instructions.
            let eq: i32 = vm.call_ok("eq", (a, b));
            let ne: i32 = vm.call_ok("ne", (a, b));
            let lt_s: i32 = vm.call_ok("lt_s", (a, b));
            let lt_u: i32 = vm.call_ok("lt_u", (a, b));
            let le_s: i32 = vm.call_ok("le_s", (a, b));
            let le_u: i32 = vm.call_ok("le_u", (a, b));
            let gt_s: i32 = vm.call_ok("gt_s", (a, b));
            let gt_u: i32 = vm.call_ok("gt_u", (a, b));
            let ge_s: i32 = vm.call_ok("ge_s", (a, b));
            let ge_u: i32 = vm.call_ok("ge_u", (a, b));

            assert_eq!(eq, i32::from(a == b));
            assert_eq!(ne, i32::from(a != b));
            assert_eq!(lt_s, i32::from(a < b));
            assert_eq!(lt_u, i32::from(au < bu));
            assert_eq!(le_s, i32::from(a <= b));
            assert_eq!(le_u, i32::from(au <= bu));
            assert_eq!(gt_s, i32::from(a > b));
            assert_eq!(gt_u, i32::from(au > bu));
            assert_eq!(ge_s, i32::from(a >= b));
            assert_eq!(ge_u, i32::from(au >= bu));

            let mask = eq
                | (ne << 1)
                | (lt_s << 2)
                | (lt_u << 3)
                | (le_s << 4)
                | (le_u << 5)
                | (gt_s << 6)
                | (gt_u << 7)
                | (ge_s << 8)
                | (ge_u << 9);
            log.assert_i32(&format!("cmp10(0x{au:08x},0x{bu:08x})"), mask, mask);
        }
    }

    log.finish()
}
