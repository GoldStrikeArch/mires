#![forbid(unsafe_code)]

use wasm_encoder::{Instruction as I, ValType};
use wasmi::TrapCode;

use crate::harness::{ModuleBuilder, SpecLog, WasmRunner};

fn build_i64_module() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let i32t = ValType::I32;
    let i64t = ValType::I64;

    // Arithmetic
    m.add_binary_op("add", i64t, i64t, I::I64Add);
    m.add_binary_op("sub", i64t, i64t, I::I64Sub);
    m.add_binary_op("mul", i64t, i64t, I::I64Mul);
    m.add_binary_op("div_s", i64t, i64t, I::I64DivS);
    m.add_binary_op("div_u", i64t, i64t, I::I64DivU);
    m.add_binary_op("rem_s", i64t, i64t, I::I64RemS);
    m.add_binary_op("rem_u", i64t, i64t, I::I64RemU);

    // Bitwise, shifts, rotates
    m.add_binary_op("and", i64t, i64t, I::I64And);
    m.add_binary_op("or", i64t, i64t, I::I64Or);
    m.add_binary_op("xor", i64t, i64t, I::I64Xor);
    m.add_binary_op("shl", i64t, i64t, I::I64Shl);
    m.add_binary_op("shr_s", i64t, i64t, I::I64ShrS);
    m.add_binary_op("shr_u", i64t, i64t, I::I64ShrU);
    m.add_binary_op("rotl", i64t, i64t, I::I64Rotl);
    m.add_binary_op("rotr", i64t, i64t, I::I64Rotr);

    // Unary counts & extensions & wraps
    m.add_unary_op("clz", i64t, i64t, I::I64Clz);
    m.add_unary_op("ctz", i64t, i64t, I::I64Ctz);
    m.add_unary_op("popcnt", i64t, i64t, I::I64Popcnt);
    m.add_unary_op("eqz", i64t, i32t, I::I64Eqz);
    m.add_unary_op("wrap_i64", i64t, i32t, I::I32WrapI64);
    m.add_unary_op("extend_i32_s", i32t, i64t, I::I64ExtendI32S);
    m.add_unary_op("extend_i32_u", i32t, i64t, I::I64ExtendI32U);
    m.add_unary_op("extend8_s", i64t, i64t, I::I64Extend8S);
    m.add_unary_op("extend16_s", i64t, i64t, I::I64Extend16S);
    m.add_unary_op("extend32_s", i64t, i64t, I::I64Extend32S);

    // Comparisons (return i32)
    m.add_binary_op("eq", i64t, i32t, I::I64Eq);
    m.add_binary_op("ne", i64t, i32t, I::I64Ne);
    m.add_binary_op("lt_s", i64t, i32t, I::I64LtS);
    m.add_binary_op("lt_u", i64t, i32t, I::I64LtU);
    m.add_binary_op("le_s", i64t, i32t, I::I64LeS);
    m.add_binary_op("le_u", i64t, i32t, I::I64LeU);
    m.add_binary_op("gt_s", i64t, i32t, I::I64GtS);
    m.add_binary_op("gt_u", i64t, i32t, I::I64GtU);
    m.add_binary_op("ge_s", i64t, i32t, I::I64GeS);
    m.add_binary_op("ge_u", i64t, i32t, I::I64GeU);

    m.finish()
}

pub fn run_i64_arithmetic_and_traps() -> usize {
    let mut log = SpecLog::new("i64_arith");
    let mut vm = WasmRunner::instantiate(&build_i64_module());

    let add_cases: &[(i64, i64)] = &[
        (0, 0),
        (1, 1),
        (-1, 1),
        (-1, -1),
        (0xffff_ffff, 1),
        (0xffff_ffff, 0xffff_ffff),
        (0x0000_0000_8000_0000, 0x0000_0000_8000_0000),
        (i64::MAX, 1),
        (i64::MIN, -1),
        (i64::MIN, i64::MIN),
        (0x3fff_ffff_ffff_ffff, 1),
        (0x0123_4567_89ab_cdef, 0x7654_3210_fedc_ba98),
    ];
    for &(a, b) in add_cases {
        let got: i64 = vm.call_ok("add", (a, b));
        log.assert_i64(
            &format!("add(0x{:016x},0x{:016x})", a as u64, b as u64),
            got,
            a.wrapping_add(b),
        );
    }

    let sub_cases: &[(i64, i64)] = &[
        (0, 0),
        (0, 1),
        (0x1_0000_0000, 1),
        (0x1_0000_0000, 0xffff_ffff),
        (i64::MIN, 1),
        (i64::MAX, -1),
        (i64::MIN, i64::MAX),
        (i64::MAX, i64::MIN),
        (0x0123_4567_0000_0000, 0x0000_0000_0000_0001),
    ];
    for &(a, b) in sub_cases {
        let got: i64 = vm.call_ok("sub", (a, b));
        log.assert_i64(
            &format!("sub(0x{:016x},0x{:016x})", a as u64, b as u64),
            got,
            a.wrapping_sub(b),
        );
    }

    let mul_cases: &[(i64, i64)] = &[
        (0, 0),
        (1, 1),
        (-1, -1),
        (0xffff_ffff, 0xffff_ffff),
        (0x1_0000_0000, 0x1_0000_0000),
        (i64::MIN, 0),
        (i64::MIN, 1),
        (i64::MIN, -1),
        (i64::MAX, -1),
        (i64::MAX, i64::MAX),
        (0x0123_4567_89ab_cdef, 0x1122_3344_5566_7789),
        (-0x0000_0100_0000_0001, 0x0000_0001_0000_0003),
    ];
    for &(a, b) in mul_cases {
        let got: i64 = vm.call_ok("mul", (a, b));
        log.assert_i64(
            &format!("mul(0x{:016x},0x{:016x})", a as u64, b as u64),
            got,
            a.wrapping_mul(b),
        );
    }

    // div_s valid + edge traps (i64::MIN / -1 and / 0)
    let div_s_cases: &[(i64, i64)] = &[
        (0, 1),
        (0, -1),
        (7, 3),
        (-7, 3),
        (7, -3),
        (-7, -3),
        (1i64 << 40, 7),
        (-(1i64 << 55), 13),
        (0x7fff_ffff_ffff_ffff, 3),
        (-0x7fff_ffff_ffff_ffff, 3),
        (0x7fff_ffff_ffff_ffff, 0x1_0000_0001),
        (i64::MIN, 1),
        (i64::MIN, 2),
        (i64::MIN, -2),
        (i64::MIN, 0x1_0000_0000),
        (i64::MIN, -0x1_0000_0000),
        (i64::MAX, -1),
        (i64::MAX, i64::MIN),
        (i64::MIN, i64::MAX),
        (i64::MIN, i64::MIN),
    ];
    for &(a, b) in div_s_cases {
        let got: i64 = vm.call_ok("div_s", (a, b));
        log.assert_i64(
            &format!("div_s(0x{:016x},0x{:016x})", a as u64, b as u64),
            got,
            a.wrapping_div(b),
        );
    }
    for &(a, b, trap) in &[
        (0i64, 0i64, TrapCode::IntegerDivisionByZero),
        (1, 0, TrapCode::IntegerDivisionByZero),
        (-1, 0, TrapCode::IntegerDivisionByZero),
        (i64::MIN, 0, TrapCode::IntegerDivisionByZero),
        (i64::MAX, 0, TrapCode::IntegerDivisionByZero),
        (i64::MIN, -1, TrapCode::IntegerOverflow),
    ] {
        let res = vm.call::<(i64, i64), i64>("div_s", (a, b));
        log.assert_trap(&format!("div_s({a},{b})"), res, trap);
    }

    // div_u valid + traps
    let div_u_cases: &[(u64, u64)] = &[
        (0, 1),
        (1, 1),
        (7, 3),
        (u64::MAX, 1),
        (u64::MAX, 2),
        (u64::MAX, 3),
        (u64::MAX, 0xffff_ffff),
        (u64::MAX, 0x1_0000_0000),
        (u64::MAX, 0x1_0000_0001),
        (0x8000_0000_0000_0000, 1),
        (0x8000_0000_0000_0000, 2),
        (0x8000_0000_0000_0000, 3),
        (0x8000_0000_0000_0000, 0x8000_0000_0000_0000),
        (0x8000_0000_0000_0000, u64::MAX),
        (0x8000_0000_0000_0001, 0x8000_0000_0000_0000),
        (0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0000),
        // Knuth Algorithm D / multi-limb quotient boundary edge cases
        (u64::MAX, 0x0000_0001_ffff_ffff),
        (u64::MAX, 0x0000_0000_8000_0001),
        (0x8000_0000_0000_0000, 0x0000_0000_8000_0001),
        (0xffff_ffff_0000_0000, 0x0000_0000_ffff_ffff),
        (0x7fff_ffff_8000_0000, 0x0000_0000_ffff_ffff),
        (0xffff_fffe_0000_0001, 0x0000_0000_ffff_ffff),
    ];
    for &(a, b) in div_u_cases {
        let got: i64 = vm.call_ok("div_u", (a as i64, b as i64));
        log.assert_i64(
            &format!("div_u(0x{a:016x},0x{b:016x})"),
            got,
            (a / b) as i64,
        );
    }
    for &a in &[0i64, 1, -1, i64::MIN, i64::MAX] {
        let res = vm.call::<(i64, i64), i64>("div_u", (a, 0));
        log.assert_trap(
            &format!("div_u({a},0)"),
            res,
            TrapCode::IntegerDivisionByZero,
        );
    }

    // rem_s valid (including i64::MIN % -1 == 0!) + traps
    let rem_s_cases: &[(i64, i64, i64)] = &[
        (0, 1, 0),
        (7, 3, 1),
        (-7, 3, -1),
        (7, -3, 1),
        (-7, -3, -1),
        (i64::MIN, -1, 0),
        (i64::MIN, 1, 0),
        (i64::MIN, 2, 0),
        (i64::MIN, -2, 0),
        (i64::MIN, 3, -2),
        (i64::MIN, -3, -2),
        (i64::MIN, 0x1_0000_0001, i64::MIN % 0x1_0000_0001),
        (i64::MAX, -1, 0),
        (i64::MAX, i64::MIN, i64::MAX),
        (i64::MIN, i64::MAX, -1),
        (i64::MIN, i64::MIN, 0),
    ];
    for &(a, b, expected) in rem_s_cases {
        let got: i64 = vm.call_ok("rem_s", (a, b));
        log.assert_i64(
            &format!("rem_s(0x{:016x},0x{:016x})", a as u64, b as u64),
            got,
            expected,
        );
    }
    for &a in &[0i64, 1, -1, i64::MIN] {
        let res = vm.call::<(i64, i64), i64>("rem_s", (a, 0));
        log.assert_trap(
            &format!("rem_s({a},0)"),
            res,
            TrapCode::IntegerDivisionByZero,
        );
    }

    // rem_u valid + traps
    let rem_u_cases: &[(u64, u64)] = &[
        (0, 1),
        (7, 3),
        (u64::MAX, 1),
        (u64::MAX, 2),
        (u64::MAX, 3),
        (u64::MAX, 0x1_0000_0000),
        (u64::MAX, 0x1_0000_0001),
        (0x8000_0000_0000_0001, 0x1_0000_0001),
        (0x8000_0000_0000_0000, u64::MAX),
    ];
    for &(a, b) in rem_u_cases {
        let got: i64 = vm.call_ok("rem_u", (a as i64, b as i64));
        log.assert_i64(
            &format!("rem_u(0x{a:016x},0x{b:016x})"),
            got,
            (a % b) as i64,
        );
    }
    for &a in &[0i64, 1, -1, i64::MIN] {
        let res = vm.call::<(i64, i64), i64>("rem_u", (a, 0));
        log.assert_trap(
            &format!("rem_u({a},0)"),
            res,
            TrapCode::IntegerDivisionByZero,
        );
    }

    log.finish()
}

pub fn run_i64_bitwise_shifts_counts_and_extends() -> usize {
    let mut log = SpecLog::new("i64_bits");
    let mut vm = WasmRunner::instantiate(&build_i64_module());

    let bit_pairs: &[(u64, u64)] = &[
        (0, 0),
        (0, u64::MAX),
        (u64::MAX, u64::MAX),
        (0x5555_5555_aaaa_aaaa, 0xaaaa_aaaa_5555_5555),
        (0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210),
        (0x8000_0000_0000_0000, 0x7fff_ffff_ffff_ffff),
    ];
    for &(a, b) in bit_pairs {
        let ai = a as i64;
        let bi = b as i64;
        log.assert_i64(
            &format!("and(0x{a:016x},0x{b:016x})"),
            vm.call_ok("and", (ai, bi)),
            (a & b) as i64,
        );
        log.assert_i64(
            &format!("or(0x{a:016x},0x{b:016x})"),
            vm.call_ok("or", (ai, bi)),
            (a | b) as i64,
        );
        log.assert_i64(
            &format!("xor(0x{a:016x},0x{b:016x})"),
            vm.call_ok("xor", (ai, bi)),
            (a ^ b) as i64,
        );
    }

    // Cross-limb mod-64 shifts
    let shift_vals: &[i64] = &[
        0,
        1,
        -1,
        i64::MIN,
        i64::MAX,
        0x0123_4567_89ab_cdef,
        -0x0123_4567_89ab_cdef,
        0x0000_0000_ffff_ffff,
        0x0000_0001_0000_0000,
    ];
    let shift_amts: &[i64] = &[
        0,
        1,
        17,
        31,
        32,
        33,
        47,
        63,
        64,
        65,
        127,
        128,
        -1,
        -31,
        -32,
        -33,
        -64,
        i64::MIN,
        i64::MAX,
    ];
    for &v in shift_vals {
        for &s in shift_amts {
            let k = (s as u64 & 63) as u32;
            log.assert_i64(
                &format!("shl(0x{:016x},{s})", v as u64),
                vm.call_ok("shl", (v, s)),
                v.wrapping_shl(k),
            );
            log.assert_i64(
                &format!("shr_s(0x{:016x},{s})", v as u64),
                vm.call_ok("shr_s", (v, s)),
                v.wrapping_shr(k),
            );
            log.assert_i64(
                &format!("shr_u(0x{:016x},{s})", v as u64),
                vm.call_ok("shr_u", (v, s)),
                ((v as u64).wrapping_shr(k)) as i64,
            );
        }
    }

    // Rotations
    let rot_vals: &[u64] = &[
        0,
        1,
        0x8000_0000_0000_0000,
        0x0000_0000_8000_0000,
        0x0123_4567_89ab_cdef,
        u64::MAX,
    ];
    let rot_amts: &[i64] = &[0, 1, 17, 31, 32, 33, 47, 63, 64, 65, -1, -33, -64];
    for &v in rot_vals {
        for &s in rot_amts {
            let k = (s as u64 & 63) as u32;
            log.assert_i64(
                &format!("rotl(0x{v:016x},{s})"),
                vm.call_ok("rotl", (v as i64, s)),
                v.rotate_left(k) as i64,
            );
            log.assert_i64(
                &format!("rotr(0x{v:016x},{s})"),
                vm.call_ok("rotr", (v as i64, s)),
                v.rotate_right(k) as i64,
            );
        }
    }

    // clz, ctz, popcnt, eqz, wrap_i64, extend8/16/32_s
    let unary_vals: &[u64] = &[
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0001,
        0x0000_0000_0000_007f,
        0x0000_0000_0000_0080,
        0x0000_0000_0000_7fff,
        0x0000_0000_0000_8000,
        0x0000_0000_7fff_ffff,
        0x0000_0000_8000_0000,
        0x0000_0000_ffff_ffff,
        0x0000_0001_0000_0000,
        0x1234_5678_9abc_de7f,
        0x1234_5678_9abc_de80,
        0x1234_5678_7fff_ffff,
        0x1234_5678_8000_0000,
        0x5555_5555_aaaa_aaaa,
        0x7fff_ffff_ffff_ffff,
        0x8000_0000_0000_0000,
        0xffff_ffff_ffff_ffff,
    ];
    for &v in unary_vals {
        let vi = v as i64;
        log.assert_i64(
            &format!("clz(0x{v:016x})"),
            vm.call_ok("clz", vi),
            i64::from(v.leading_zeros()),
        );
        log.assert_i64(
            &format!("ctz(0x{v:016x})"),
            vm.call_ok("ctz", vi),
            i64::from(v.trailing_zeros()),
        );
        log.assert_i64(
            &format!("popcnt(0x{v:016x})"),
            vm.call_ok("popcnt", vi),
            i64::from(v.count_ones()),
        );
        log.assert_i32(
            &format!("eqz(0x{v:016x})"),
            vm.call_ok("eqz", vi),
            i32::from(v == 0),
        );
        log.assert_i32(
            &format!("wrap_i64(0x{v:016x})"),
            vm.call_ok("wrap_i64", vi),
            v as i32,
        );
        log.assert_i64(
            &format!("extend8_s(0x{v:016x})"),
            vm.call_ok("extend8_s", vi),
            i64::from(vi as i8),
        );
        log.assert_i64(
            &format!("extend16_s(0x{v:016x})"),
            vm.call_ok("extend16_s", vi),
            i64::from(vi as i16),
        );
        log.assert_i64(
            &format!("extend32_s(0x{v:016x})"),
            vm.call_ok("extend32_s", vi),
            i64::from(vi as i32),
        );
    }

    for &x in &[
        0i32,
        1,
        -1,
        0x7fff_ffff,
        i32::MIN,
        0x1234_5678,
        -0x1234_5678,
    ] {
        log.assert_i64(
            &format!("extend_i32_s(0x{:08x})", x as u32),
            vm.call_ok("extend_i32_s", x),
            i64::from(x),
        );
        log.assert_i64(
            &format!("extend_i32_u(0x{:08x})", x as u32),
            vm.call_ok("extend_i32_u", x),
            i64::from(x as u32),
        );
    }

    log.finish()
}

pub fn run_i64_comparisons() -> usize {
    let mut log = SpecLog::new("i64_cmp");
    let mut vm = WasmRunner::instantiate(&build_i64_module());

    let vals: &[i64] = &[
        0,
        1,
        -1,
        0xffff_ffff,
        0x1_0000_0000,
        0x1_0000_0001,
        -0x1_0000_0000,
        i64::MIN,
        i64::MIN + 1,
        i64::MAX - 1,
        i64::MAX,
    ];
    for &a in vals {
        for &b in vals {
            let au = a as u64;
            let bu = b as u64;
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
            log.assert_i32(&format!("cmp10(0x{au:016x},0x{bu:016x})"), mask, mask);
        }
    }

    log.finish()
}
