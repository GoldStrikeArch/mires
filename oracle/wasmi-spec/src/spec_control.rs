#![forbid(unsafe_code)]

use std::borrow::Cow;

use wasm_encoder::{BlockType, ConstExpr, Instruction as I, ValType};
use wasmi::TrapCode;

use crate::harness::{ModuleBuilder, SpecLog, WasmRunner};

fn build_control_module() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let i32t = ValType::I32;
    let i64t = ValType::I64;
    let f32t = ValType::F32;
    let f64t = ValType::F64;

    // Mutable global counter for side-effect verification
    let g_counter = m.add_global(i32t, true, ConstExpr::i32_const(100));

    // Pre-register function types for call_indirect & multi-value blocks
    let ty_i32_to_i32 = m.add_type(&[i32t], &[i32t]);
    let ty_i32_i32_to_i32 = m.add_type(&[i32t, i32t], &[i32t]);
    let ty_i32_i64_to_i64_i32 = m.add_type(&[i32t, i64t], &[i64t, i32t]);
    let ty_empty_to_i32_i64 = m.add_type(&[], &[i32t, i64t]);
    let ty_i32_i64_loop = m.add_type(&[i32t, i64t], &[i32t, i64t]);

    // 0: nested_blocks(x: i32) -> i32
    // Exercises nested block/loop/if/else/br/br_if/return/nop/drop
    m.add_func(Some("nested_blocks"), &[i32t], &[i32t], &[(1, i32t)], |f| {
        // local 1 = acc = 0
        f.instruction(&I::I32Const(0));
        f.instruction(&I::LocalSet(1));

        // Early return if x < 0
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Const(0));
        f.instruction(&I::I32LtS);
        f.instruction(&I::If(BlockType::Empty));
        f.instruction(&I::I32Const(-999));
        f.instruction(&I::Return);
        f.instruction(&I::End);

        // Outer value-producing block
        f.instruction(&I::Block(BlockType::Result(i32t)));
        f.instruction(&I::Block(BlockType::Empty));
        f.instruction(&I::Loop(BlockType::Empty));
        // if x == 0: break out of loop (to enclosing empty block)
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Eqz);
        f.instruction(&I::BrIf(1));

        // if x == 7: break directly to outer value block with acc + 7000
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Const(7));
        f.instruction(&I::I32Eq);
        f.instruction(&I::If(BlockType::Empty));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::I32Const(7000));
        f.instruction(&I::I32Add);
        f.instruction(&I::Br(3)); // outer block!
        // dead unreachable after br must NOT trap!
        f.instruction(&I::Unreachable);
        f.instruction(&I::End);

        // acc += x * x; x -= 1; continue loop
        f.instruction(&I::Nop);
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Mul);
        f.instruction(&I::I32Add);
        f.instruction(&I::LocalSet(1));

        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Sub);
        f.instruction(&I::LocalSet(0));
        f.instruction(&I::Br(0)); // repeat loop
        f.instruction(&I::End); // end loop
        f.instruction(&I::End); // end inner block
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::End); // end outer value block
    });

    // 1: br_table_dispatch(idx: i32) -> i32
    // Targets: [0->10, 1->20, 2->30, 3->10 (duplicate), 4->50], default -> 999
    m.add_func(Some("br_table_dispatch"), &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::Block(BlockType::Result(i32t))); // depth 4 (final result)
        f.instruction(&I::Block(BlockType::Empty)); // depth 3 (default)
        f.instruction(&I::Block(BlockType::Empty)); // depth 2 (case 4)
        f.instruction(&I::Block(BlockType::Empty)); // depth 1 (case 2)
        f.instruction(&I::Block(BlockType::Empty)); // depth 0 (case 1)
        f.instruction(&I::Block(BlockType::Empty)); // depth 0 inside -> shift by +1
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::BrTable(Cow::Borrowed(&[0, 1, 2, 0, 3]), 4));
        f.instruction(&I::End); // case 0 or 3
        f.instruction(&I::I32Const(10));
        f.instruction(&I::Br(4));
        f.instruction(&I::End); // case 1
        f.instruction(&I::I32Const(20));
        f.instruction(&I::Br(3));
        f.instruction(&I::End); // case 2
        f.instruction(&I::I32Const(30));
        f.instruction(&I::Br(2));
        f.instruction(&I::End); // case 4
        f.instruction(&I::I32Const(50));
        f.instruction(&I::Br(1));
        f.instruction(&I::End); // default
        f.instruction(&I::I32Const(999));
        f.instruction(&I::End); // final result block
    });

    // 2: br_table_value(idx: i32, payload: i32) -> i32
    // Value-carrying br_table: carries value on stack directly out of value block!
    m.add_func(Some("br_table_value"), &[i32t, i32t], &[i32t], &[], |f| {
        f.instruction(&I::Block(BlockType::Result(i32t))); // depth 2
        f.instruction(&I::Block(BlockType::Result(i32t))); // depth 1
        f.instruction(&I::Block(BlockType::Result(i32t))); // depth 0
        f.instruction(&I::LocalGet(1)); // value carried by br_table
        f.instruction(&I::LocalGet(0)); // table index
        f.instruction(&I::BrTable(Cow::Borrowed(&[0, 1]), 2));
        f.instruction(&I::End); // depth 0: payload + 100
        f.instruction(&I::I32Const(100));
        f.instruction(&I::I32Add);
        f.instruction(&I::Br(1));
        f.instruction(&I::End); // depth 1: payload * 2
        f.instruction(&I::I32Const(2));
        f.instruction(&I::I32Mul);
        f.instruction(&I::End); // depth 2: default returns payload untouched
    });

    // 3 & 4: Mutual recursion: is_even(n) / is_odd(n)
    let fn_is_even = 3u32;
    let fn_is_odd = 4u32;
    let idx_even = m.add_func(Some("is_even"), &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Eqz);
        f.instruction(&I::If(BlockType::Result(i32t)));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::Else);
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Sub);
        f.instruction(&I::Call(fn_is_odd));
        f.instruction(&I::End);
    });
    assert_eq!(idx_even, fn_is_even);

    let idx_odd = m.add_func(Some("is_odd"), &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Eqz);
        f.instruction(&I::If(BlockType::Result(i32t)));
        f.instruction(&I::I32Const(0));
        f.instruction(&I::Else);
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Sub);
        f.instruction(&I::Call(fn_is_even));
        f.instruction(&I::End);
    });
    assert_eq!(idx_odd, fn_is_odd);

    // 5: Ackermann function ack(m, n) - heavy non-tail recursion!
    let fn_ack = 5u32;
    let idx_ack = m.add_func(Some("ack"), &[i32t, i32t], &[i32t], &[], |f| {
        // if m == 0 { n + 1 }
        // else if n == 0 { ack(m - 1, 1) }
        // else { ack(m - 1, ack(m, n - 1)) }
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Eqz);
        f.instruction(&I::If(BlockType::Result(i32t)));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Add);
        f.instruction(&I::Else);
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::I32Eqz);
        f.instruction(&I::If(BlockType::Result(i32t)));
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Sub);
        f.instruction(&I::I32Const(1));
        f.instruction(&I::Call(fn_ack));
        f.instruction(&I::Else);
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Sub);
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Sub);
        f.instruction(&I::Call(fn_ack));
        f.instruction(&I::Call(fn_ack));
        f.instruction(&I::End);
        f.instruction(&I::End);
    });
    assert_eq!(idx_ack, fn_ack);

    // 6: infinite recursion for StackOverflow trap
    let fn_inf_rec = 6u32;
    let idx_inf = m.add_func(Some("stack_overflow"), &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Add);
        f.instruction(&I::Call(fn_inf_rec));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Add);
    });
    assert_eq!(idx_inf, fn_inf_rec);

    // 7, 8, 9, 10: Targets for call_indirect table
    let fn_t_double = m.add_func(None, &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Const(2));
        f.instruction(&I::I32Mul);
    });
    let fn_t_square = m.add_func(None, &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Mul);
    });
    let fn_t_add2 = m.add_func(None, &[i32t, i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::I32Add);
    });
    let fn_t_multival = m.add_func(None, &[i32t, i64t], &[i64t, i32t], &[], |f| {
        // returns (b * 3 + a as i64, a ^ 0x55)
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::I64Const(3));
        f.instruction(&I::I64Mul);
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I64ExtendI32S);
        f.instruction(&I::I64Add);
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Const(0x55));
        f.instruction(&I::I32Xor);
    });

    // Funcref table of size 8:
    //   slot 0: fn_t_double (i32 -> i32)
    //   slot 1: fn_t_square (i32 -> i32)
    //   slot 2: NULL (uninitialized!)
    //   slot 3: fn_t_add2   (i32, i32 -> i32)
    //   slot 4: fn_t_multival (i32, i64 -> i64, i32)
    //   slots 5..8: NULL
    let table0 = m.add_funcref_table(8, Some(16));
    m.add_active_elements(table0, 0, vec![fn_t_double, fn_t_square]);
    m.add_active_elements(table0, 3, vec![fn_t_add2, fn_t_multival]);

    // call_indirect dispatchers
    m.add_func(Some("indirect_unary"), &[i32t, i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::CallIndirect {
            type_index: ty_i32_to_i32,
            table_index: table0,
        });
    });
    m.add_func(
        Some("indirect_binary"),
        &[i32t, i32t, i32t],
        &[i32t],
        &[],
        |f| {
            f.instruction(&I::LocalGet(0));
            f.instruction(&I::LocalGet(1));
            f.instruction(&I::LocalGet(2));
            f.instruction(&I::CallIndirect {
                type_index: ty_i32_i32_to_i32,
                table_index: table0,
            });
        },
    );
    m.add_func(
        Some("indirect_multival"),
        &[i32t, i64t, i32t],
        &[i64t, i32t],
        &[],
        |f| {
            f.instruction(&I::LocalGet(0));
            f.instruction(&I::LocalGet(1));
            f.instruction(&I::LocalGet(2));
            f.instruction(&I::CallIndirect {
                type_index: ty_i32_i64_to_i64_i32,
                table_index: table0,
            });
        },
    );

    // Multi-value return: divmod_and_prod(n: i32, d: i32) -> (i32, i32, i64)
    // Returns (n / d, n % d, (n as i64) * (d as i64))
    m.add_func(
        Some("multival_compute"),
        &[i32t, i32t],
        &[i32t, i32t, i64t],
        &[],
        |f| {
            // result 0: n / d
            f.instruction(&I::LocalGet(0));
            f.instruction(&I::LocalGet(1));
            f.instruction(&I::I32DivS);
            // result 1: n % d
            f.instruction(&I::LocalGet(0));
            f.instruction(&I::LocalGet(1));
            f.instruction(&I::I32RemS);
            // result 2: (n as i64) * (d as i64)
            f.instruction(&I::LocalGet(0));
            f.instruction(&I::I64ExtendI32S);
            f.instruction(&I::LocalGet(1));
            f.instruction(&I::I64ExtendI32S);
            f.instruction(&I::I64Mul);
        },
    );

    // Real multi-value loop & block function: mv_loop_sum(n: i32) -> (i32, i64)
    // Returns (n, sum_{k=1..=n} k^2) with multi-value block & loop parameters/results!
    m.add_func(
        Some("mv_loop_sum"),
        &[i32t],
        &[i32t, i64t],
        &[(1, i32t), (1, i64t)],
        |f| {
            // local 1 = k, local 2 = acc
            f.instruction(&I::Block(BlockType::FunctionType(ty_empty_to_i32_i64)));
            f.instruction(&I::LocalGet(0));
            f.instruction(&I::I64Const(0));
            f.instruction(&I::Loop(BlockType::FunctionType(ty_i32_i64_loop)));
            // Pop loop params (k, acc) into locals
            f.instruction(&I::LocalSet(2));
            f.instruction(&I::LocalSet(1));
            // if k <= 0: br out of block with (original n, acc)
            f.instruction(&I::LocalGet(1));
            f.instruction(&I::I32Const(0));
            f.instruction(&I::I32LeS);
            f.instruction(&I::If(BlockType::Empty));
            f.instruction(&I::LocalGet(0));
            f.instruction(&I::LocalGet(2));
            f.instruction(&I::Br(2)); // exits outer multi-value block with (i32, i64)!
            f.instruction(&I::End);
            // Next iteration: push (k - 1, acc + (k as i64) * (k as i64)) and br 0 (back to loop!)
            f.instruction(&I::LocalGet(1));
            f.instruction(&I::I32Const(1));
            f.instruction(&I::I32Sub);
            f.instruction(&I::LocalGet(2));
            f.instruction(&I::LocalGet(1));
            f.instruction(&I::I64ExtendI32S);
            f.instruction(&I::LocalGet(1));
            f.instruction(&I::I64ExtendI32S);
            f.instruction(&I::I64Mul);
            f.instruction(&I::I64Add);
            f.instruction(&I::Br(0));
            f.instruction(&I::End); // end loop
            f.instruction(&I::End); // end block
        },
    );

    // Multi-value 3-tuple return: swap_and_mix(a: i32, b: i64) -> (i64, i32, f64)
    m.add_func(
        Some("swap_and_mix"),
        &[i32t, i64t],
        &[i64t, i32t, f64t],
        &[],
        |f| {
            f.instruction(&I::LocalGet(1));
            f.instruction(&I::LocalGet(0));
            f.instruction(&I::I64ExtendI32S);
            f.instruction(&I::I64Add);
            f.instruction(&I::LocalGet(0));
            f.instruction(&I::I32Const(17));
            f.instruction(&I::I32Mul);
            f.instruction(&I::LocalGet(1));
            f.instruction(&I::F64ConvertI64S);
            f.instruction(&I::F64Const(0.5.into()));
            f.instruction(&I::F64Mul);
        },
    );

    // Unreachable live & dead branches
    m.add_func(Some("maybe_unreachable"), &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::If(BlockType::Result(i32t)));
        f.instruction(&I::Unreachable);
        f.instruction(&I::Else);
        f.instruction(&I::I32Const(77));
        f.instruction(&I::End);
    });

    // Select & typed select across i32, i64, f32, f64
    m.add_func(Some("select_i32"), &[i32t, i32t, i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::LocalGet(2));
        f.instruction(&I::Select);
    });
    m.add_func(Some("select_i64"), &[i64t, i64t, i32t], &[i64t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::LocalGet(2));
        f.instruction(&I::TypedSelect(i64t));
    });
    m.add_func(Some("select_f32"), &[f32t, f32t, i32t], &[f32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::LocalGet(2));
        f.instruction(&I::TypedSelect(f32t));
    });
    m.add_func(Some("select_f64"), &[f64t, f64t, i32t], &[f64t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::LocalGet(2));
        f.instruction(&I::TypedSelect(f64t));
    });

    // Globals get/set
    m.add_func(Some("bump_global"), &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::GlobalGet(g_counter));
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Add);
        f.instruction(&I::GlobalSet(g_counter));
        f.instruction(&I::GlobalGet(g_counter));
    });

    m.finish()
}

pub fn run_control_flow_and_br_table() -> usize {
    let mut log = SpecLog::new("control_flow");
    let mut vm = WasmRunner::instantiate(&build_control_module());

    // nested_blocks
    let expected_nested = |x: i32| -> i32 {
        if x < 0 {
            return -999;
        }
        let mut acc = 0i32;
        let mut cur = x;
        while cur > 0 {
            if cur == 7 {
                return acc + 7000;
            }
            acc = acc.wrapping_add(cur.wrapping_mul(cur));
            cur -= 1;
        }
        acc
    };
    for &x in &[-5, -1, 0, 1, 3, 6, 7, 10, 12] {
        let got: i32 = vm.call_ok("nested_blocks", x);
        log.assert_i32(&format!("nested_blocks({x})"), got, expected_nested(x));
    }

    // br_table_dispatch (valid indices + duplicates + OOB positive & negative indices -> default)
    for &(idx, exp) in &[
        (0, 10),
        (1, 20),
        (2, 30),
        (3, 10),
        (4, 50),
        (5, 999),
        (6, 999),
        (100, 999),
        (-1, 999),
        (i32::MIN, 999),
        (i32::MAX, 999),
    ] {
        let got: i32 = vm.call_ok("br_table_dispatch", idx);
        log.assert_i32(&format!("br_table_dispatch({idx})"), got, exp);
    }

    // Value-carrying br_table
    for &(idx, payload, exp) in &[
        (0, 15, 115),
        (1, 15, 30),
        (2, 15, 15),
        (-1, 42, 42),
        (99, -7, -7),
    ] {
        let got: i32 = vm.call_ok("br_table_value", (idx, payload));
        log.assert_i32(&format!("br_table_value({idx},{payload})"), got, exp);
    }

    // unreachable live vs dead
    log.assert_i32(
        "maybe_unreachable(0)",
        vm.call_ok("maybe_unreachable", 0i32),
        77,
    );
    log.assert_trap(
        "maybe_unreachable(1)",
        vm.call::<i32, i32>("maybe_unreachable", 1),
        TrapCode::UnreachableCodeReached,
    );
    log.assert_trap(
        "maybe_unreachable(-1)",
        vm.call::<i32, i32>("maybe_unreachable", -1),
        TrapCode::UnreachableCodeReached,
    );

    // select & typed select
    for &cond in &[0i32, 1, -1, i32::MIN, 0x1234_5678] {
        let exp_i32 = if cond != 0 { 111 } else { 222 };
        let exp_i64 = if cond != 0 {
            0x1111_2222_3333_4444i64
        } else {
            -0x5555_6666_7777_8888i64
        };
        let exp_f32 = if cond != 0 { -0.0f32 } else { 0.0f32 };
        let exp_f64 = if cond != 0 { f64::NEG_INFINITY } else { 3.5f64 };
        log.assert_i32(
            &format!("select_i32({cond})"),
            vm.call_ok("select_i32", (111, 222, cond)),
            exp_i32,
        );
        log.assert_i64(
            &format!("select_i64({cond})"),
            vm.call_ok(
                "select_i64",
                (0x1111_2222_3333_4444i64, -0x5555_6666_7777_8888i64, cond),
            ),
            exp_i64,
        );
        log.assert_f32_bits(
            &format!("select_f32({cond})"),
            vm.call_ok("select_f32", (-0.0f32, 0.0f32, cond)),
            exp_f32.to_bits(),
        );
        log.assert_f64_bits(
            &format!("select_f64({cond})"),
            vm.call_ok("select_f64", (f64::NEG_INFINITY, 3.5f64, cond)),
            exp_f64.to_bits(),
        );
    }

    // Mutable global persistence
    log.assert_i32("bump_global(0)", vm.call_ok("bump_global", 0i32), 100);
    log.assert_i32("bump_global(25)", vm.call_ok("bump_global", 25i32), 125);
    log.assert_i32("bump_global(-30)", vm.call_ok("bump_global", -30i32), 95);

    log.finish()
}

pub fn run_recursion_call_indirect_and_multivalue() -> usize {
    let mut log = SpecLog::new("ctrl_calls_mv");
    let mut vm = WasmRunner::instantiate(&build_control_module());

    // Mutual recursion: is_even / is_odd
    for &n in &[0, 1, 2, 7, 16, 31, 64, 127] {
        log.assert_i32(
            &format!("is_even({n})"),
            vm.call_ok("is_even", n),
            i32::from(n % 2 == 0),
        );
        log.assert_i32(
            &format!("is_odd({n})"),
            vm.call_ok("is_odd", n),
            i32::from(n % 2 == 1),
        );
    }

    // Non-tail recursion: Ackermann
    for &(m, n, exp) in &[
        (0, 0, 1),
        (0, 5, 6),
        (1, 5, 7),
        (2, 4, 11),
        (3, 0, 5),
        (3, 1, 13),
        (3, 2, 29),
        (3, 3, 61),
        (3, 4, 125),
    ] {
        log.assert_i32(&format!("ack({m},{n})"), vm.call_ok("ack", (m, n)), exp);
    }

    // Stack overflow trap inside wasmi
    log.assert_trap(
        "stack_overflow(0)",
        vm.call::<i32, i32>("stack_overflow", 0),
        TrapCode::StackOverflow,
    );

    // call_indirect: valid calls + BadSignature + IndirectCallToNull + TableOutOfBounds
    log.assert_i32(
        "indirect_unary(21,slot=0:double)",
        vm.call_ok("indirect_unary", (21, 0)),
        42,
    );
    log.assert_i32(
        "indirect_unary(-9,slot=1:square)",
        vm.call_ok("indirect_unary", (-9, 1)),
        81,
    );
    log.assert_i32(
        "indirect_binary(13,29,slot=3:add2)",
        vm.call_ok("indirect_binary", (13, 29, 3)),
        42,
    );

    let (mv_a, mv_b): (i64, i32) = vm.call_ok("indirect_multival", (0x12, 1000i64, 4));
    log.assert_i64("indirect_multival.0", mv_a, 3018);
    log.assert_i32("indirect_multival.1", mv_b, 0x12 ^ 0x55);

    // Type mismatch traps
    log.assert_trap(
        "indirect_unary(slot=3:BadSignature)",
        vm.call::<(i32, i32), i32>("indirect_unary", (5, 3)),
        TrapCode::BadSignature,
    );
    log.assert_trap(
        "indirect_binary(slot=0:BadSignature)",
        vm.call::<(i32, i32, i32), i32>("indirect_binary", (5, 6, 0)),
        TrapCode::BadSignature,
    );
    log.assert_trap(
        "indirect_multival(slot=1:BadSignature)",
        vm.call::<(i32, i64, i32), (i64, i32)>("indirect_multival", (1, 2, 1)),
        TrapCode::BadSignature,
    );

    // Uninitialized (null) table slot traps
    for &slot in &[2, 5, 7] {
        log.assert_trap(
            &format!("indirect_unary(slot={slot}:Null)"),
            vm.call::<(i32, i32), i32>("indirect_unary", (1, slot)),
            TrapCode::IndirectCallToNull,
        );
    }

    // Out-of-bounds table index traps (including negative / u32::MAX)
    for &slot in &[8, 9, 100, -1, i32::MIN] {
        log.assert_trap(
            &format!("indirect_unary(slot={slot}:OOB)"),
            vm.call::<(i32, i32), i32>("indirect_unary", (1, slot)),
            TrapCode::TableOutOfBounds,
        );
    }

    // Multi-value loop & block
    for &n in &[0i32, 1, 5, 10, 50, 200] {
        let (out_n, sum_sq): (i32, i64) = vm.call_ok("mv_loop_sum", n);
        let expected_sum: i64 = (1..=i64::from(n)).map(|k| k * k).sum();
        log.assert_i32(&format!("mv_loop_sum({n}).0"), out_n, n);
        log.assert_i64(&format!("mv_loop_sum({n}).1"), sum_sq, expected_sum);
    }

    // Multi-value 3-tuple return
    for &(a, b) in &[
        (7i32, 100i64),
        (-11, -1_000_000_001i64),
        (i32::MAX, i64::MIN / 4),
    ] {
        let (r0, r1, r2): (i64, i32, f64) = vm.call_ok("swap_and_mix", (a, b));
        log.assert_i64(
            &format!("swap_and_mix({a},{b}).0"),
            r0,
            b.wrapping_add(i64::from(a)),
        );
        log.assert_i32(&format!("swap_and_mix({a},{b}).1"), r1, a.wrapping_mul(17));
        log.assert_f64_bits(
            &format!("swap_and_mix({a},{b}).2"),
            r2,
            ((b as f64) * 0.5).to_bits(),
        );
    }

    // Multi-value divmod+product trap & success
    let (q, r, prod): (i32, i32, i64) = vm.call_ok("multival_compute", (-17, 5));
    log.assert_i32("multival_compute(-17,5).q", q, -3);
    log.assert_i32("multival_compute(-17,5).r", r, -2);
    log.assert_i64("multival_compute(-17,5).prod", prod, -85);
    log.assert_trap(
        "multival_compute(1,0)",
        vm.call::<(i32, i32), (i32, i32, i64)>("multival_compute", (1, 0)),
        TrapCode::IntegerDivisionByZero,
    );

    log.finish()
}
