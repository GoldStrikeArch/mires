#![forbid(unsafe_code)]

use wasm_encoder::{Instruction as I, ValType};
use wasmi::TrapCode;

use crate::harness::{ModuleBuilder, SpecLog, WasmRunner, memarg};

fn build_memory_module() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let i32t = ValType::I32;
    let i64t = ValType::I64;
    let f32t = ValType::F32;
    let f64t = ValType::F64;

    // 1 initial page (65536 bytes), max 4 pages (262144 bytes)
    let mem0 = m.add_memory(Some("mem"), 1, Some(4));

    // Active data segment at offset 16
    m.add_active_data(
        mem0,
        16,
        vec![
            0x00, 0x11, 0x22, 0x33, 0x7f, 0x80, 0xfe, 0xff, 0xde, 0xad, 0xbe, 0xef,
        ],
    );
    // Passive data segment (index 1) for memory.init / data.drop
    let passive_idx = m.add_passive_data(b"WASM-CORE-SPEC-BULK-MEM!".to_vec());

    // memory.size / memory.grow / memory.fill / memory.copy / memory.init / data.drop
    m.add_func(Some("mem_size"), &[], &[i32t], &[], |f| {
        f.instruction(&I::MemorySize(mem0));
    });
    m.add_func(Some("mem_grow"), &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::MemoryGrow(mem0));
    });
    m.add_func(Some("mem_fill"), &[i32t, i32t, i32t], &[], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::LocalGet(2));
        f.instruction(&I::MemoryFill(mem0));
    });
    m.add_func(Some("mem_copy"), &[i32t, i32t, i32t], &[], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::LocalGet(2));
        f.instruction(&I::MemoryCopy {
            src_mem: mem0,
            dst_mem: mem0,
        });
    });
    m.add_func(Some("mem_init"), &[i32t, i32t, i32t], &[], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::LocalGet(2));
        f.instruction(&I::MemoryInit {
            mem: mem0,
            data_index: passive_idx,
        });
    });
    m.add_func(Some("data_drop"), &[], &[], &[], |f| {
        f.instruction(&I::DataDrop(passive_idx));
    });

    // Full-width loads & stores (align=0 permits any unaligned offset, align=natural too)
    m.add_func(Some("i32_load"), &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Load(memarg(0, 0)));
    });
    // Pure in-Wasm f32/f64 load->store bit-preservation across linear memory
    m.add_func(Some("mem_copy_f32_raw"), &[i32t, i32t], &[], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::F32Load(memarg(0, 0)));
        f.instruction(&I::F32Store(memarg(0, 0)));
    });
    m.add_func(Some("mem_copy_f64_raw"), &[i32t, i32t], &[], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::F64Load(memarg(0, 0)));
        f.instruction(&I::F64Store(memarg(0, 0)));
    });
    m.add_func(Some("i32_load_off32"), &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Load(memarg(32, 2)));
    });
    m.add_func(Some("i64_load"), &[i32t], &[i64t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I64Load(memarg(0, 0)));
    });
    m.add_func(Some("f32_load"), &[i32t], &[f32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::F32Load(memarg(0, 0)));
    });
    m.add_func(Some("f64_load"), &[i32t], &[f64t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::F64Load(memarg(0, 0)));
    });

    m.add_func(Some("i32_store"), &[i32t, i32t], &[], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::I32Store(memarg(0, 0)));
    });
    m.add_func(Some("i64_store"), &[i32t, i64t], &[], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::I64Store(memarg(0, 0)));
    });
    m.add_func(Some("f32_store"), &[i32t, f32t], &[], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::F32Store(memarg(0, 0)));
    });
    m.add_func(Some("f64_store"), &[i32t, f64t], &[], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::F64Store(memarg(0, 0)));
    });

    // Sub-width sign/zero-extending loads
    m.add_func(Some("i32_load8_s"), &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Load8S(memarg(0, 0)));
    });
    m.add_func(Some("i32_load8_u"), &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Load8U(memarg(0, 0)));
    });
    m.add_func(Some("i32_load16_s"), &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Load16S(memarg(0, 0)));
    });
    m.add_func(Some("i32_load16_u"), &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Load16U(memarg(0, 0)));
    });
    m.add_func(Some("i64_load8_s"), &[i32t], &[i64t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I64Load8S(memarg(0, 0)));
    });
    m.add_func(Some("i64_load8_u"), &[i32t], &[i64t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I64Load8U(memarg(0, 0)));
    });
    m.add_func(Some("i64_load16_s"), &[i32t], &[i64t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I64Load16S(memarg(0, 0)));
    });
    m.add_func(Some("i64_load16_u"), &[i32t], &[i64t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I64Load16U(memarg(0, 0)));
    });
    m.add_func(Some("i64_load32_s"), &[i32t], &[i64t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I64Load32S(memarg(0, 0)));
    });
    m.add_func(Some("i64_load32_u"), &[i32t], &[i64t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I64Load32U(memarg(0, 0)));
    });

    // Partial stores
    m.add_func(Some("i32_store8"), &[i32t, i32t], &[], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::I32Store8(memarg(0, 0)));
    });
    m.add_func(Some("i32_store16"), &[i32t, i32t], &[], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::I32Store16(memarg(0, 0)));
    });
    m.add_func(Some("i64_store8"), &[i32t, i64t], &[], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::I64Store8(memarg(0, 0)));
    });
    m.add_func(Some("i64_store16"), &[i32t, i64t], &[], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::I64Store16(memarg(0, 0)));
    });
    m.add_func(Some("i64_store32"), &[i32t, i64t], &[], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::LocalGet(1));
        f.instruction(&I::I64Store32(memarg(0, 0)));
    });

    m.finish()
}

pub fn run_memory_grow_fill_copy_and_init() -> usize {
    let mut log = SpecLog::new("mem_bulk");
    let mut vm = WasmRunner::instantiate(&build_memory_module());

    // Initial active data check
    let init_bytes = vm.read_memory("mem", 16, 12);
    log.assert_bytes_hex(
        "active_data_16",
        &init_bytes,
        &[
            0x00, 0x11, 0x22, 0x33, 0x7f, 0x80, 0xfe, 0xff, 0xde, 0xad, 0xbe, 0xef,
        ],
    );

    // memory.size & memory.grow
    log.assert_i32("mem_size.init", vm.call_ok("mem_size", ()), 1);
    log.assert_i32("mem_grow(0)", vm.call_ok("mem_grow", 0i32), 1);
    log.assert_i32("mem_size.after0", vm.call_ok("mem_size", ()), 1);
    log.assert_i32("mem_grow(2)", vm.call_ok("mem_grow", 2i32), 1);
    log.assert_i32("mem_size.after2", vm.call_ok("mem_size", ()), 3);

    // Verify newly grown page is zero-initialized
    log.assert_i64("grown_page_zero", vm.call_ok("i64_load", 65536i32), 0);
    // Write across old/new page boundary (65532..65540)
    vm.call_ok::<(i32, i64), ()>("i64_store", (65532, 0x0123_4567_89ab_cdefu64 as i64));
    log.assert_i64(
        "cross_page_i64",
        vm.call_ok("i64_load", 65532i32),
        0x0123_4567_89ab_cdefu64 as i64,
    );

    // Exceed max (4 pages) returns -1 without changing size
    log.assert_i32("mem_grow(2).fail", vm.call_ok("mem_grow", 2i32), -1);
    log.assert_i32("mem_size.still3", vm.call_ok("mem_size", ()), 3);
    log.assert_i32("mem_grow(1).ok", vm.call_ok("mem_grow", 1i32), 3);
    log.assert_i32("mem_size.max4", vm.call_ok("mem_size", ()), 4);
    log.assert_i32("mem_grow(1).fail", vm.call_ok("mem_grow", 1i32), -1);
    log.assert_i32("mem_grow(u32::MAX).fail", vm.call_ok("mem_grow", -1i32), -1);

    // memory.fill
    vm.call_ok::<(i32, i32, i32), ()>("mem_fill", (256, 0xa5, 16));
    log.assert_bytes_hex(
        "mem_fill_256",
        &vm.read_memory("mem", 256, 16),
        &[0xa5u8; 16],
    );
    // Zero-length fill at exact end of 4-page memory (262144) succeeds!
    vm.call_ok::<(i32, i32, i32), ()>("mem_fill", (4 * 65536, 0xff, 0));
    log.record_line("mem_fill(end,0)", "ok");
    // Zero-length fill past end traps!
    log.assert_trap(
        "mem_fill(end+1,0)",
        vm.call::<(i32, i32, i32), ()>("mem_fill", (4 * 65536 + 1, 0xff, 0)),
        TrapCode::MemoryOutOfBounds,
    );
    log.assert_trap(
        "mem_fill(end-4,8)",
        vm.call::<(i32, i32, i32), ()>("mem_fill", (4 * 65536 - 4, 0x11, 8)),
        TrapCode::MemoryOutOfBounds,
    );

    // memory.copy: non-overlapping, overlapping forward (dst > src), overlapping backward (dst < src), self-copy
    let pattern: Vec<u8> = (0u8..32)
        .map(|i| i.wrapping_mul(7).wrapping_add(3))
        .collect();
    vm.write_memory("mem", 1024, &pattern);

    // Non-overlapping copy
    vm.call_ok::<(i32, i32, i32), ()>("mem_copy", (1100, 1024, 32));
    log.assert_bytes_hex(
        "mem_copy.disjoint",
        &vm.read_memory("mem", 1100, 32),
        &pattern,
    );

    // Overlapping FORWARD copy (dst = 1024 + 5, src = 1024, len = 24)
    let mut ref_fwd = pattern.clone();
    ref_fwd.copy_within(0..24, 5);
    vm.call_ok::<(i32, i32, i32), ()>("mem_copy", (1029, 1024, 24));
    log.assert_bytes_hex(
        "mem_copy.overlap_fwd",
        &vm.read_memory("mem", 1024, 32),
        &ref_fwd,
    );

    // Overlapping BACKWARD copy (dst = 1024, src = 1024 + 7, len = 23)
    let mut ref_bwd = ref_fwd.clone();
    ref_bwd.copy_within(7..30, 0);
    vm.call_ok::<(i32, i32, i32), ()>("mem_copy", (1024, 1031, 23));
    log.assert_bytes_hex(
        "mem_copy.overlap_bwd",
        &vm.read_memory("mem", 1024, 32),
        &ref_bwd,
    );

    // Self-copy (dst == src)
    vm.call_ok::<(i32, i32, i32), ()>("mem_copy", (1024, 1024, 32));
    log.assert_bytes_hex("mem_copy.self", &vm.read_memory("mem", 1024, 32), &ref_bwd);

    // Zero-length copy at end of memory succeeds; OOB traps
    vm.call_ok::<(i32, i32, i32), ()>("mem_copy", (4 * 65536, 4 * 65536, 0));
    log.record_line("mem_copy(end,end,0)", "ok");
    log.assert_trap(
        "mem_copy.oob_dst",
        vm.call::<(i32, i32, i32), ()>("mem_copy", (4 * 65536 - 4, 0, 8)),
        TrapCode::MemoryOutOfBounds,
    );
    log.assert_trap(
        "mem_copy.oob_src",
        vm.call::<(i32, i32, i32), ()>("mem_copy", (0, 4 * 65536 - 4, 8)),
        TrapCode::MemoryOutOfBounds,
    );

    // memory.init & data.drop
    vm.call_ok::<(i32, i32, i32), ()>("mem_init", (2048, 5, 10));
    log.assert_bytes_hex(
        "mem_init.slice",
        &vm.read_memory("mem", 2048, 10),
        b"CORE-SPEC-",
    );
    vm.call_ok::<(), ()>("data_drop", ());
    // After data.drop, non-zero init traps MemoryOutOfBounds, zero-length init at (0,0,0) succeeds
    vm.call_ok::<(i32, i32, i32), ()>("mem_init", (2048, 0, 0));
    log.record_line("mem_init.after_drop_zero", "ok");
    log.assert_trap(
        "mem_init.after_drop_nonzero",
        vm.call::<(i32, i32, i32), ()>("mem_init", (2048, 0, 1)),
        TrapCode::MemoryOutOfBounds,
    );

    log.finish()
}

pub fn run_memory_unaligned_subwidth_and_oob() -> usize {
    let mut log = SpecLog::new("mem_views");
    let mut vm = WasmRunner::instantiate(&build_memory_module());

    // Aligned & unaligned i32 / i64 / f32 / f64 stores & loads across offsets +0..+7
    let base = 4096i32;
    for off in 0..8i32 {
        let addr = base + off;
        let v32 = (0x1234_5678u32.rotate_left((off as u32) * 3)) as i32;
        vm.call_ok::<(i32, i32), ()>("i32_store", (addr, v32));
        log.assert_i32(
            &format!("i32_unaligned(+{off})"),
            vm.call_ok("i32_load", addr),
            v32,
        );
        // Verify little-endian byte representation via host view
        log.assert_bytes_hex(
            &format!("i32_le_bytes(+{off})"),
            &vm.read_memory("mem", addr as usize, 4),
            &v32.to_le_bytes(),
        );

        let v64 = (0x0123_4567_89ab_cdefu64.rotate_left((off as u32) * 5)) as i64;
        vm.call_ok::<(i32, i64), ()>("i64_store", (addr + 32, v64));
        log.assert_i64(
            &format!("i64_unaligned(+{off})"),
            vm.call_ok("i64_load", addr + 32),
            v64,
        );
        log.assert_bytes_hex(
            &format!("i64_le_bytes(+{off})"),
            &vm.read_memory("mem", (addr + 32) as usize, 8),
            &v64.to_le_bytes(),
        );

        let vf32 = f32::from_bits(if off % 2 == 0 {
            0x8000_0000
        } else {
            0x0000_0001 + off as u32
        });
        vm.call_ok::<(i32, f32), ()>("f32_store", (addr + 64, vf32));
        log.assert_f32_bits(
            &format!("f32_unaligned(+{off})"),
            vm.call_ok("f32_load", addr + 64),
            vf32.to_bits(),
        );

        let vf64 = f64::from_bits(if off % 2 == 0 {
            0x8000_0000_0000_0000
        } else {
            0x4009_21fb_5444_2d18u64 ^ (off as u64)
        });
        vm.call_ok::<(i32, f64), ()>("f64_store", (addr + 96, vf64));
        log.assert_f64_bits(
            &format!("f64_unaligned(+{off})"),
            vm.call_ok("f64_load", addr + 96),
            vf64.to_bits(),
        );
    }

    // Verify unaligned f32/f64 load+store in linear memory preserves arbitrary NaN payloads
    for &(off, bits32, bits64) in &[
        (0i32, 0x7fc0_1234u32, 0x7ff8_1234_5678_9abcu64),
        (3, 0xffc0_cafe, 0xfff8_dead_beef_1337),
        (5, 0x7f80_0001, 0x7ff0_0000_0000_0001),
    ] {
        let src = 4500 + off;
        let dst = 4600 + off;
        vm.call_ok::<(i32, i32), ()>("i32_store", (src, bits32 as i32));
        vm.call_ok::<(i32, i32), ()>("mem_copy_f32_raw", (dst, src));
        log.assert_i32(
            &format!("f32_mem_nan_bits(+{off})"),
            vm.call_ok("i32_load", dst),
            bits32 as i32,
        );

        vm.call_ok::<(i32, i64), ()>("i64_store", (src + 16, bits64 as i64));
        vm.call_ok::<(i32, i32), ()>("mem_copy_f64_raw", (dst + 16, src + 16));
        log.assert_i64(
            &format!("f64_mem_nan_bits(+{off})"),
            vm.call_ok("i64_load", dst + 16),
            bits64 as i64,
        );
    }

    // Sub-width extending loads on sign boundaries (0x7f, 0x80, 0x7fff, 0x8000, 0x7fffffff, 0x80000000)
    // Placed at an unaligned base offset (5001) to stress byte-view shifting!
    let sb_base = 5001i32;
    let payload: [u8; 16] = [
        0x7f, 0x80, 0xff, 0x00, // bytes 0..4
        0xff, 0x7f, 0x00, 0x80, // LE u16: 0x7fff (+32767), 0x8000 (-32768)
        0xff, 0xff, 0xff, 0x7f, // LE u32: 0x7fff_ffff
        0x00, 0x00, 0x00, 0x80, // LE u32: 0x8000_0000
    ];
    vm.write_memory("mem", sb_base as usize, &payload);

    log.assert_i32("i32.load8_s(0x7f)", vm.call_ok("i32_load8_s", sb_base), 127);
    log.assert_i32("i32.load8_u(0x7f)", vm.call_ok("i32_load8_u", sb_base), 127);
    log.assert_i32(
        "i32.load8_s(0x80)",
        vm.call_ok("i32_load8_s", sb_base + 1),
        -128,
    );
    log.assert_i32(
        "i32.load8_u(0x80)",
        vm.call_ok("i32_load8_u", sb_base + 1),
        128,
    );
    log.assert_i32(
        "i32.load8_s(0xff)",
        vm.call_ok("i32_load8_s", sb_base + 2),
        -1,
    );
    log.assert_i32(
        "i32.load8_u(0xff)",
        vm.call_ok("i32_load8_u", sb_base + 2),
        255,
    );

    log.assert_i32(
        "i32.load16_s(0x7fff)",
        vm.call_ok("i32_load16_s", sb_base + 4),
        32767,
    );
    log.assert_i32(
        "i32.load16_u(0x7fff)",
        vm.call_ok("i32_load16_u", sb_base + 4),
        32767,
    );
    log.assert_i32(
        "i32.load16_s(0x8000)",
        vm.call_ok("i32_load16_s", sb_base + 6),
        -32768,
    );
    log.assert_i32(
        "i32.load16_u(0x8000)",
        vm.call_ok("i32_load16_u", sb_base + 6),
        32768,
    );

    log.assert_i64(
        "i64.load8_s(0x80)",
        vm.call_ok("i64_load8_s", sb_base + 1),
        -128,
    );
    log.assert_i64(
        "i64.load8_u(0x80)",
        vm.call_ok("i64_load8_u", sb_base + 1),
        128,
    );
    log.assert_i64(
        "i64.load16_s(0x8000)",
        vm.call_ok("i64_load16_s", sb_base + 6),
        -32768,
    );
    log.assert_i64(
        "i64.load16_u(0x8000)",
        vm.call_ok("i64_load16_u", sb_base + 6),
        32768,
    );
    log.assert_i64(
        "i64.load32_s(0x7fffffff)",
        vm.call_ok("i64_load32_s", sb_base + 8),
        0x7fff_ffff,
    );
    log.assert_i64(
        "i64.load32_u(0x7fffffff)",
        vm.call_ok("i64_load32_u", sb_base + 8),
        0x7fff_ffff,
    );
    log.assert_i64(
        "i64.load32_s(0x80000000)",
        vm.call_ok("i64_load32_s", sb_base + 12),
        -0x8000_0000,
    );
    log.assert_i64(
        "i64.load32_u(0x80000000)",
        vm.call_ok("i64_load32_u", sb_base + 12),
        0x8000_0000,
    );

    // Partial stores must NOT overwrite adjacent sentinel bytes!
    let ps_base = 6003i32; // unaligned
    vm.write_memory("mem", ps_base as usize, &[0xcc; 16]);
    vm.call_ok::<(i32, i32), ()>("i32_store8", (ps_base + 1, 0x1234_56ab));
    vm.call_ok::<(i32, i32), ()>("i32_store16", (ps_base + 3, 0x9988_7766u32 as i32));
    vm.call_ok::<(i32, i64), ()>("i64_store8", (ps_base + 6, 0x1122_3344_5566_77dd));
    vm.call_ok::<(i32, i64), ()>("i64_store16", (ps_base + 8, 0x1122_3344_5566_eeff));
    vm.call_ok::<(i32, i64), ()>(
        "i64_store32",
        (ps_base + 11, 0xaaaa_bbbb_1234_5678u64 as i64),
    );
    log.assert_bytes_hex(
        "partial_stores",
        &vm.read_memory("mem", ps_base as usize, 16),
        &[
            0xcc, 0xab, 0xcc, 0x66, 0x77, 0xcc, 0xdd, 0xcc, 0xff, 0xee, 0xcc, 0x78, 0x56, 0x34,
            0x12, 0xcc,
        ],
    );

    // Exact end-of-page boundary accesses vs 1-byte-past OOB traps (1 page = 65536 bytes)
    vm.call_ok::<(i32, i32), ()>("i32_store8", (65535, 0x5a));
    log.assert_i32(
        "boundary.last_byte",
        vm.call_ok("i32_load8_u", 65535i32),
        0x5a,
    );
    vm.call_ok::<(i32, i32), ()>("i32_store", (65532, 0x0a0b_0c0d));
    log.assert_i32(
        "boundary.last_i32",
        vm.call_ok("i32_load", 65532i32),
        0x0a0b_0c0d,
    );
    vm.call_ok::<(i32, i64), ()>("i64_store", (65528, 0x1122_3344_5566_7788));
    log.assert_i64(
        "boundary.last_i64",
        vm.call_ok("i64_load", 65528i32),
        0x1122_3344_5566_7788,
    );

    // OOB traps (1 byte past end, and 33-bit addr + static offset overflow!)
    log.assert_trap(
        "oob.load8_u(65536)",
        vm.call::<i32, i32>("i32_load8_u", 65536),
        TrapCode::MemoryOutOfBounds,
    );
    log.assert_trap(
        "oob.i32_load(65533)",
        vm.call::<i32, i32>("i32_load", 65533),
        TrapCode::MemoryOutOfBounds,
    );
    log.assert_trap(
        "oob.i64_load(65529)",
        vm.call::<i32, i64>("i64_load", 65529),
        TrapCode::MemoryOutOfBounds,
    );
    log.assert_trap(
        "oob.f64_load(65529)",
        vm.call::<i32, f64>("f64_load", 65529),
        TrapCode::MemoryOutOfBounds,
    );
    log.assert_trap(
        "oob.i32_store(65533)",
        vm.call::<(i32, i32), ()>("i32_store", (65533, 1)),
        TrapCode::MemoryOutOfBounds,
    );
    log.assert_trap(
        "oob.i64_store(65529)",
        vm.call::<(i32, i64), ()>("i64_store", (65529, 1)),
        TrapCode::MemoryOutOfBounds,
    );
    // Wasm effective address is unsigned 33-bit (addr + offset), NEVER wraps mod 2^32!
    // i32_load_off32 has static offset=32; addr = -16 (0xffff_fff0) -> 0x1_0000_0010 -> MUST trap!
    log.assert_trap(
        "oob.addr_plus_offset_no_wrap",
        vm.call::<i32, i32>("i32_load_off32", -16i32),
        TrapCode::MemoryOutOfBounds,
    );
    log.assert_trap(
        "oob.addr_u32_max",
        vm.call::<i32, i32>("i32_load", -1i32),
        TrapCode::MemoryOutOfBounds,
    );

    log.finish()
}
