#![forbid(unsafe_code)]

use wasm_encoder::{BlockType, Instruction as I, ValType};

use crate::harness::{ModuleBuilder, SpecLog, WasmRunner, memarg};

// ============================================================================
// Workload 1: Iterative (i64) + Recursive (i32) Fibonacci in Wasm
// ============================================================================

fn build_fib_module() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let i32t = ValType::I32;
    let i64t = ValType::I64;

    // 0: fib_iter(n: i32) -> i64
    // locals: 1=a(i64), 2=b(i64), 3=tmp(i64), 4=i(i32)
    m.add_func(
        Some("fib_iter"),
        &[i32t],
        &[i64t],
        &[(3, i64t), (1, i32t)],
        |f| {
            f.instruction(&I::I64Const(0));
            f.instruction(&I::LocalSet(1)); // a = 0
            f.instruction(&I::I64Const(1));
            f.instruction(&I::LocalSet(2)); // b = 1
            f.instruction(&I::I32Const(0));
            f.instruction(&I::LocalSet(4)); // i = 0

            f.instruction(&I::Block(BlockType::Empty));
            f.instruction(&I::Loop(BlockType::Empty));
            f.instruction(&I::LocalGet(4));
            f.instruction(&I::LocalGet(0));
            f.instruction(&I::I32GeS);
            f.instruction(&I::BrIf(1));

            // tmp = a + b; a = b; b = tmp; i += 1
            f.instruction(&I::LocalGet(1));
            f.instruction(&I::LocalGet(2));
            f.instruction(&I::I64Add);
            f.instruction(&I::LocalSet(3));
            f.instruction(&I::LocalGet(2));
            f.instruction(&I::LocalSet(1));
            f.instruction(&I::LocalGet(3));
            f.instruction(&I::LocalSet(2));
            f.instruction(&I::LocalGet(4));
            f.instruction(&I::I32Const(1));
            f.instruction(&I::I32Add);
            f.instruction(&I::LocalSet(4));
            f.instruction(&I::Br(0));
            f.instruction(&I::End);
            f.instruction(&I::End);

            f.instruction(&I::LocalGet(1));
        },
    );

    // 1: fib_rec(n: i32) -> i32
    let fn_fib_rec = 1u32;
    let idx = m.add_func(Some("fib_rec"), &[i32t], &[i32t], &[], |f| {
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Const(2));
        f.instruction(&I::I32LtS);
        f.instruction(&I::If(BlockType::Result(i32t)));
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::Else);
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Sub);
        f.instruction(&I::Call(fn_fib_rec));
        f.instruction(&I::LocalGet(0));
        f.instruction(&I::I32Const(2));
        f.instruction(&I::I32Sub);
        f.instruction(&I::Call(fn_fib_rec));
        f.instruction(&I::I32Add);
        f.instruction(&I::End);
    });
    assert_eq!(idx, fn_fib_rec);

    m.finish()
}

pub fn run_workload_fibonacci() -> usize {
    let mut log = SpecLog::new("wl_fib");
    let mut vm = WasmRunner::instantiate(&build_fib_module());

    let mut a = 0i64;
    let mut b = 1i64;
    for n in 0..=92i32 {
        let got_iter: i64 = vm.call_ok("fib_iter", n);
        assert_eq!(got_iter, a, "fib_iter({n}) mismatch");
        if n <= 20 {
            let got_rec: i32 = vm.call_ok("fib_rec", n);
            assert_eq!(i64::from(got_rec), a, "fib_rec({n}) mismatch");
            log.trace("fib", &format!("n={n:02} iter={got_iter} rec={got_rec}"));
        } else if n % 6 == 0 || n == 92 {
            log.trace("fib", &format!("n={n:02} iter={got_iter}"));
        }
        let next = a.wrapping_add(b);
        a = b;
        b = next;
    }

    log.finish()
}

// ============================================================================
// Workload 2: FIPS 180-4 SHA-256 Compression in Wasm Linear Memory
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const SHA256_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

// Memory layout for SHA-256 Wasm module:
//   0x0000..0x0100: K[0..64] (64 x u32 LE = 256 bytes, active data segment)
//   0x0100..0x0200: W[0..64] message schedule scratch (64 x u32 LE = 256 bytes)
//   0x0200..0x0220: H[0..8]  state (8 x u32 LE = 32 bytes)
//   0x0400..      : input 64-byte block buffer
const K_BASE: u64 = 0x0000;
const W_BASE: u64 = 0x0100;
const H_BASE: u64 = 0x0200;
const BLK_BASE: u64 = 0x0400;

fn build_sha256_module() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let i32t = ValType::I32;
    let mem0 = m.add_memory(Some("mem"), 1, Some(1));

    let mut k_bytes = Vec::with_capacity(256);
    for &k in &SHA256_K {
        k_bytes.extend_from_slice(&k.to_le_bytes());
    }
    m.add_active_data(mem0, K_BASE as u32, k_bytes);

    // init_state()
    m.add_func(Some("init_state"), &[], &[], &[], |f| {
        for (i, &iv) in SHA256_IV.iter().enumerate() {
            f.instruction(&I::I32Const((H_BASE as i32) + (i as i32) * 4));
            f.instruction(&I::I32Const(iv as i32));
            f.instruction(&I::I32Store(memarg(0, 2)));
        }
    });

    // compress_block(blk_ptr: i32) -> i32 (returns H[0] ^ H[7] quick checksum)
    // Locals:
    //   0: blk_ptr (param)
    //   1: i
    //   2..=9: a, b, c, d, e, f, g, h
    //   10: s0, 11: s1, 12: temp1, 13: temp2, 14: word
    m.add_func(
        Some("compress_block"),
        &[i32t],
        &[i32t],
        &[(14, i32t)],
        |f| {
            let l_ptr = 0;
            let l_i = 1;
            let (l_a, l_b, l_c, l_d, l_e, l_f, l_g, l_h) = (2, 3, 4, 5, 6, 7, 8, 9);
            let (l_s0, l_s1, l_t1, l_t2, l_w) = (10, 11, 12, 13, 14);

            // 1) Load 16 big-endian u32 words from blk_ptr into W[0..16]
            f.instruction(&I::I32Const(0));
            f.instruction(&I::LocalSet(l_i));
            f.instruction(&I::Block(BlockType::Empty));
            f.instruction(&I::Loop(BlockType::Empty));
            f.instruction(&I::LocalGet(l_i));
            f.instruction(&I::I32Const(16));
            f.instruction(&I::I32GeU);
            f.instruction(&I::BrIf(1));

            // w_addr = W_BASE + i*4
            f.instruction(&I::LocalGet(l_i));
            f.instruction(&I::I32Const(2));
            f.instruction(&I::I32Shl);
            f.instruction(&I::I32Const(W_BASE as i32));
            f.instruction(&I::I32Add);

            // b_addr = blk_ptr + i*4 -> load 4 bytes BE
            // (b0 << 24) | (b1 << 16) | (b2 << 8) | b3
            for (byte_idx, shift) in [(0u64, 24i32), (1, 16), (2, 8), (3, 0)] {
                f.instruction(&I::LocalGet(l_ptr));
                f.instruction(&I::LocalGet(l_i));
                f.instruction(&I::I32Const(2));
                f.instruction(&I::I32Shl);
                f.instruction(&I::I32Add);
                f.instruction(&I::I32Load8U(memarg(byte_idx, 0)));
                if shift > 0 {
                    f.instruction(&I::I32Const(shift));
                    f.instruction(&I::I32Shl);
                }
                if byte_idx > 0 {
                    f.instruction(&I::I32Or);
                }
            }
            f.instruction(&I::I32Store(memarg(0, 2)));

            f.instruction(&I::LocalGet(l_i));
            f.instruction(&I::I32Const(1));
            f.instruction(&I::I32Add);
            f.instruction(&I::LocalSet(l_i));
            f.instruction(&I::Br(0));
            f.instruction(&I::End);
            f.instruction(&I::End);

            // 2) Extend W[16..64]
            f.instruction(&I::I32Const(16));
            f.instruction(&I::LocalSet(l_i));
            f.instruction(&I::Block(BlockType::Empty));
            f.instruction(&I::Loop(BlockType::Empty));
            f.instruction(&I::LocalGet(l_i));
            f.instruction(&I::I32Const(64));
            f.instruction(&I::I32GeU);
            f.instruction(&I::BrIf(1));

            // s0 = rotr(W[i-15], 7) ^ rotr(W[i-15], 18) ^ (W[i-15] >> 3)
            let load_w_rel = |f: &mut wasm_encoder::Function, delta: i32| {
                f.instruction(&I::LocalGet(l_i));
                f.instruction(&I::I32Const(delta));
                f.instruction(&I::I32Sub);
                f.instruction(&I::I32Const(2));
                f.instruction(&I::I32Shl);
                f.instruction(&I::I32Load(memarg(W_BASE, 2)));
            };

            load_w_rel(f, 15);
            f.instruction(&I::LocalTee(l_w));
            f.instruction(&I::I32Const(7));
            f.instruction(&I::I32Rotr);
            f.instruction(&I::LocalGet(l_w));
            f.instruction(&I::I32Const(18));
            f.instruction(&I::I32Rotr);
            f.instruction(&I::I32Xor);
            f.instruction(&I::LocalGet(l_w));
            f.instruction(&I::I32Const(3));
            f.instruction(&I::I32ShrU);
            f.instruction(&I::I32Xor);
            f.instruction(&I::LocalSet(l_s0));

            // s1 = rotr(W[i-2], 17) ^ rotr(W[i-2], 19) ^ (W[i-2] >> 10)
            load_w_rel(f, 2);
            f.instruction(&I::LocalTee(l_w));
            f.instruction(&I::I32Const(17));
            f.instruction(&I::I32Rotr);
            f.instruction(&I::LocalGet(l_w));
            f.instruction(&I::I32Const(19));
            f.instruction(&I::I32Rotr);
            f.instruction(&I::I32Xor);
            f.instruction(&I::LocalGet(l_w));
            f.instruction(&I::I32Const(10));
            f.instruction(&I::I32ShrU);
            f.instruction(&I::I32Xor);
            f.instruction(&I::LocalSet(l_s1));

            // W[i] = W[i-16] + s0 + W[i-7] + s1
            f.instruction(&I::LocalGet(l_i));
            f.instruction(&I::I32Const(2));
            f.instruction(&I::I32Shl);
            load_w_rel(f, 16);
            f.instruction(&I::LocalGet(l_s0));
            f.instruction(&I::I32Add);
            load_w_rel(f, 7);
            f.instruction(&I::I32Add);
            f.instruction(&I::LocalGet(l_s1));
            f.instruction(&I::I32Add);
            f.instruction(&I::I32Store(memarg(W_BASE, 2)));

            f.instruction(&I::LocalGet(l_i));
            f.instruction(&I::I32Const(1));
            f.instruction(&I::I32Add);
            f.instruction(&I::LocalSet(l_i));
            f.instruction(&I::Br(0));
            f.instruction(&I::End);
            f.instruction(&I::End);

            // 3) Load working variables a..h from H[0..8]
            for (idx, reg) in [l_a, l_b, l_c, l_d, l_e, l_f, l_g, l_h].iter().enumerate() {
                f.instruction(&I::I32Const((idx * 4) as i32));
                f.instruction(&I::I32Load(memarg(H_BASE, 2)));
                f.instruction(&I::LocalSet(*reg));
            }

            // 4) 64 compression rounds
            f.instruction(&I::I32Const(0));
            f.instruction(&I::LocalSet(l_i));
            f.instruction(&I::Block(BlockType::Empty));
            f.instruction(&I::Loop(BlockType::Empty));
            f.instruction(&I::LocalGet(l_i));
            f.instruction(&I::I32Const(64));
            f.instruction(&I::I32GeU);
            f.instruction(&I::BrIf(1));

            // S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
            f.instruction(&I::LocalGet(l_e));
            f.instruction(&I::I32Const(6));
            f.instruction(&I::I32Rotr);
            f.instruction(&I::LocalGet(l_e));
            f.instruction(&I::I32Const(11));
            f.instruction(&I::I32Rotr);
            f.instruction(&I::I32Xor);
            f.instruction(&I::LocalGet(l_e));
            f.instruction(&I::I32Const(25));
            f.instruction(&I::I32Rotr);
            f.instruction(&I::I32Xor);
            f.instruction(&I::LocalSet(l_s1));

            // ch = (e & f) ^ ((~e) & g)
            // temp1 = h + S1 + ch + K[i] + W[i]
            f.instruction(&I::LocalGet(l_h));
            f.instruction(&I::LocalGet(l_s1));
            f.instruction(&I::I32Add);
            f.instruction(&I::LocalGet(l_e));
            f.instruction(&I::LocalGet(l_f));
            f.instruction(&I::I32And);
            f.instruction(&I::LocalGet(l_e));
            f.instruction(&I::I32Const(-1));
            f.instruction(&I::I32Xor);
            f.instruction(&I::LocalGet(l_g));
            f.instruction(&I::I32And);
            f.instruction(&I::I32Xor);
            f.instruction(&I::I32Add);
            f.instruction(&I::LocalGet(l_i));
            f.instruction(&I::I32Const(2));
            f.instruction(&I::I32Shl);
            f.instruction(&I::I32Load(memarg(K_BASE, 2)));
            f.instruction(&I::I32Add);
            f.instruction(&I::LocalGet(l_i));
            f.instruction(&I::I32Const(2));
            f.instruction(&I::I32Shl);
            f.instruction(&I::I32Load(memarg(W_BASE, 2)));
            f.instruction(&I::I32Add);
            f.instruction(&I::LocalSet(l_t1));

            // S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
            f.instruction(&I::LocalGet(l_a));
            f.instruction(&I::I32Const(2));
            f.instruction(&I::I32Rotr);
            f.instruction(&I::LocalGet(l_a));
            f.instruction(&I::I32Const(13));
            f.instruction(&I::I32Rotr);
            f.instruction(&I::I32Xor);
            f.instruction(&I::LocalGet(l_a));
            f.instruction(&I::I32Const(22));
            f.instruction(&I::I32Rotr);
            f.instruction(&I::I32Xor);
            f.instruction(&I::LocalSet(l_s0));

            // maj = (a & b) ^ (a & c) ^ (b & c)
            // temp2 = S0 + maj
            f.instruction(&I::LocalGet(l_s0));
            f.instruction(&I::LocalGet(l_a));
            f.instruction(&I::LocalGet(l_b));
            f.instruction(&I::I32And);
            f.instruction(&I::LocalGet(l_a));
            f.instruction(&I::LocalGet(l_c));
            f.instruction(&I::I32And);
            f.instruction(&I::I32Xor);
            f.instruction(&I::LocalGet(l_b));
            f.instruction(&I::LocalGet(l_c));
            f.instruction(&I::I32And);
            f.instruction(&I::I32Xor);
            f.instruction(&I::I32Add);
            f.instruction(&I::LocalSet(l_t2));

            // Shift registers: h=g, g=f, f=e, e=d+t1, d=c, c=b, b=a, a=t1+t2
            f.instruction(&I::LocalGet(l_g));
            f.instruction(&I::LocalSet(l_h));
            f.instruction(&I::LocalGet(l_f));
            f.instruction(&I::LocalSet(l_g));
            f.instruction(&I::LocalGet(l_e));
            f.instruction(&I::LocalSet(l_f));
            f.instruction(&I::LocalGet(l_d));
            f.instruction(&I::LocalGet(l_t1));
            f.instruction(&I::I32Add);
            f.instruction(&I::LocalSet(l_e));
            f.instruction(&I::LocalGet(l_c));
            f.instruction(&I::LocalSet(l_d));
            f.instruction(&I::LocalGet(l_b));
            f.instruction(&I::LocalSet(l_c));
            f.instruction(&I::LocalGet(l_a));
            f.instruction(&I::LocalSet(l_b));
            f.instruction(&I::LocalGet(l_t1));
            f.instruction(&I::LocalGet(l_t2));
            f.instruction(&I::I32Add);
            f.instruction(&I::LocalSet(l_a));

            f.instruction(&I::LocalGet(l_i));
            f.instruction(&I::I32Const(1));
            f.instruction(&I::I32Add);
            f.instruction(&I::LocalSet(l_i));
            f.instruction(&I::Br(0));
            f.instruction(&I::End);
            f.instruction(&I::End);

            // 5) Add compressed chunk back to H[0..8]
            for (idx, reg) in [l_a, l_b, l_c, l_d, l_e, l_f, l_g, l_h].iter().enumerate() {
                let off = (idx * 4) as i32;
                f.instruction(&I::I32Const(off));
                f.instruction(&I::I32Const(off));
                f.instruction(&I::I32Load(memarg(H_BASE, 2)));
                f.instruction(&I::LocalGet(*reg));
                f.instruction(&I::I32Add);
                f.instruction(&I::I32Store(memarg(H_BASE, 2)));
            }

            // Return H[0] ^ H[7]
            f.instruction(&I::I32Const(0));
            f.instruction(&I::I32Load(memarg(H_BASE, 2)));
            f.instruction(&I::I32Const(28));
            f.instruction(&I::I32Load(memarg(H_BASE, 2)));
            f.instruction(&I::I32Xor);
        },
    );

    m.finish()
}

fn sha256_wasm(vm: &mut WasmRunner, msg: &[u8], log: Option<(&mut SpecLog, &str)>) -> String {
    vm.call_ok::<(), ()>("init_state", ());
    // FIPS 180-4 padding
    let bit_len = (msg.len() as u64) * 8;
    let mut padded = msg.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    let mut log_opt = log;
    for (blk_idx, chunk) in padded.as_chunks::<64>().0.iter().enumerate() {
        vm.write_memory("mem", BLK_BASE as usize, chunk);
        let chk = vm.call_ok::<i32, i32>("compress_block", BLK_BASE as i32) as u32;
        if let Some((ref mut l, tag)) = log_opt {
            l.trace(
                "sha256_blk",
                &format!("{tag}[{blk_idx:02}].h0_xor_h7=0x{chk:08x}"),
            );
        }
    }
    let raw = vm.read_memory("mem", H_BASE as usize, 32);
    let mut hex = String::with_capacity(64);
    for &w in raw.as_chunks::<4>().0 {
        let word = u32::from_le_bytes(w);
        use core::fmt::Write as _;
        let _ = write!(&mut hex, "{word:08x}");
    }
    hex
}

pub fn run_workload_sha256() -> usize {
    let mut log = SpecLog::new("wl_sha256");
    let mut vm = WasmRunner::instantiate(&build_sha256_module());

    // Official NIST FIPS 180-4 SHA-256 test vectors!
    let vectors: &[(&str, &[u8], &str)] = &[
        (
            "empty",
            b"",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            "abc",
            b"abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            "448bit",
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
        (
            "896bit",
            b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
        ),
    ];

    for &(name, msg, expected) in vectors {
        let got = sha256_wasm(&mut vm, msg, Some((&mut log, name)));
        assert_eq!(got, expected, "SHA-256 mismatch for `{name}`");
        log.trace("sha256", &format!("{name}={got}"));
    }

    // 1000-byte deterministic multi-block pattern (16 blocks -> per-block trace!)
    let pattern: Vec<u8> = (0..1000).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
    let got_pat = sha256_wasm(&mut vm, &pattern, Some((&mut log, "pat1000")));
    log.trace("sha256", &format!("pattern1000={got_pat}"));

    log.finish()
}

// ============================================================================
// Workload 3: IEEE 802.3 CRC32 (table-driven, table built inside Wasm!)
// ============================================================================

const CRC_TABLE_BASE: u64 = 0x0000;
const CRC_BUF_BASE: usize = 0x1000;

fn build_crc32_module() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let i32t = ValType::I32;
    m.add_memory(Some("mem"), 1, Some(1));

    // init_table() - builds 256-entry IEEE 802.3 reflected CRC32 table at offset 0
    // locals: 0=i, 1=c, 2=k
    m.add_func(Some("init_table"), &[], &[], &[(3, i32t)], |f| {
        let (l_i, l_c, l_k) = (0, 1, 2);
        f.instruction(&I::I32Const(0));
        f.instruction(&I::LocalSet(l_i));
        f.instruction(&I::Block(BlockType::Empty));
        f.instruction(&I::Loop(BlockType::Empty));
        f.instruction(&I::LocalGet(l_i));
        f.instruction(&I::I32Const(256));
        f.instruction(&I::I32GeU);
        f.instruction(&I::BrIf(1));

        f.instruction(&I::LocalGet(l_i));
        f.instruction(&I::LocalSet(l_c));
        f.instruction(&I::I32Const(0));
        f.instruction(&I::LocalSet(l_k));
        f.instruction(&I::Block(BlockType::Empty));
        f.instruction(&I::Loop(BlockType::Empty));
        f.instruction(&I::LocalGet(l_k));
        f.instruction(&I::I32Const(8));
        f.instruction(&I::I32GeU);
        f.instruction(&I::BrIf(1));

        // if (c & 1) != 0 { c = 0xedb88320 ^ (c >> 1) } else { c = c >> 1 }
        f.instruction(&I::LocalGet(l_c));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32And);
        f.instruction(&I::If(BlockType::Result(i32t)));
        f.instruction(&I::I32Const(0xedb8_8320u32 as i32));
        f.instruction(&I::LocalGet(l_c));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32ShrU);
        f.instruction(&I::I32Xor);
        f.instruction(&I::Else);
        f.instruction(&I::LocalGet(l_c));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32ShrU);
        f.instruction(&I::End);
        f.instruction(&I::LocalSet(l_c));

        f.instruction(&I::LocalGet(l_k));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Add);
        f.instruction(&I::LocalSet(l_k));
        f.instruction(&I::Br(0));
        f.instruction(&I::End);
        f.instruction(&I::End);

        // table[i] = c
        f.instruction(&I::LocalGet(l_i));
        f.instruction(&I::I32Const(2));
        f.instruction(&I::I32Shl);
        f.instruction(&I::LocalGet(l_c));
        f.instruction(&I::I32Store(memarg(CRC_TABLE_BASE, 2)));

        f.instruction(&I::LocalGet(l_i));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Add);
        f.instruction(&I::LocalSet(l_i));
        f.instruction(&I::Br(0));
        f.instruction(&I::End);
        f.instruction(&I::End);
    });

    // crc32(ptr: i32, len: i32) -> i32
    // locals: 0=ptr, 1=len, 2=crc, 3=i
    m.add_func(Some("crc32"), &[i32t, i32t], &[i32t], &[(2, i32t)], |f| {
        let (l_ptr, l_len, l_crc, l_i) = (0, 1, 2, 3);
        f.instruction(&I::I32Const(-1));
        f.instruction(&I::LocalSet(l_crc));
        f.instruction(&I::I32Const(0));
        f.instruction(&I::LocalSet(l_i));

        f.instruction(&I::Block(BlockType::Empty));
        f.instruction(&I::Loop(BlockType::Empty));
        f.instruction(&I::LocalGet(l_i));
        f.instruction(&I::LocalGet(l_len));
        f.instruction(&I::I32GeU);
        f.instruction(&I::BrIf(1));

        // idx = (crc ^ mem[ptr + i]) & 0xff
        // crc = table[idx] ^ (crc >>> 8)
        f.instruction(&I::LocalGet(l_crc));
        f.instruction(&I::LocalGet(l_ptr));
        f.instruction(&I::LocalGet(l_i));
        f.instruction(&I::I32Add);
        f.instruction(&I::I32Load8U(memarg(0, 0)));
        f.instruction(&I::I32Xor);
        f.instruction(&I::I32Const(0xff));
        f.instruction(&I::I32And);
        f.instruction(&I::I32Const(2));
        f.instruction(&I::I32Shl);
        f.instruction(&I::I32Load(memarg(CRC_TABLE_BASE, 2)));
        f.instruction(&I::LocalGet(l_crc));
        f.instruction(&I::I32Const(8));
        f.instruction(&I::I32ShrU);
        f.instruction(&I::I32Xor);
        f.instruction(&I::LocalSet(l_crc));

        f.instruction(&I::LocalGet(l_i));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Add);
        f.instruction(&I::LocalSet(l_i));
        f.instruction(&I::Br(0));
        f.instruction(&I::End);
        f.instruction(&I::End);

        f.instruction(&I::LocalGet(l_crc));
        f.instruction(&I::I32Const(-1));
        f.instruction(&I::I32Xor);
    });

    m.finish()
}

fn crc32_ref(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

pub fn run_workload_crc32() -> usize {
    let mut log = SpecLog::new("wl_crc32");
    let mut vm = WasmRunner::instantiate(&build_crc32_module());
    vm.call_ok::<(), ()>("init_table", ());

    // Verify sampled entries of the Wasm-generated 256-entry CRC32 lookup table
    for &idx in &[0usize, 1, 2, 16, 128, 255] {
        let bytes = vm.read_memory("mem", idx * 4, 4);
        let entry = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        log.trace("crc32_tbl", &format!("table[{idx}]=0x{entry:08x}"));
    }

    let prng_buf: Vec<u8> = {
        let mut s = 0x1234_5678u32;
        (0..4096)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s & 0xff) as u8
            })
            .collect()
    };

    let cases: &[(&str, &[u8])] = &[
        ("empty", b""),
        ("check_123456789", b"123456789"),
        ("quick_fox", b"The quick brown fox jumps over the lazy dog"),
        ("all_bytes", &[0x00, 0x01, 0x7f, 0x80, 0xfe, 0xff]),
        ("prng_4096", &prng_buf),
    ];

    for &(name, data) in cases {
        vm.write_memory("mem", CRC_BUF_BASE, data);
        let got =
            vm.call_ok::<(i32, i32), i32>("crc32", (CRC_BUF_BASE as i32, data.len() as i32)) as u32;
        let expected = crc32_ref(data);
        if name == "check_123456789" {
            assert_eq!(
                got, 0xcbf4_3926,
                "canonical IEEE CRC32 check value mismatch"
            );
        }
        assert_eq!(got, expected, "CRC32 mismatch for `{name}`");
        log.trace("crc32", &format!("{name}=0x{got:08x}"));
    }

    log.finish()
}

// ============================================================================
// Workload 4: In-Place Recursive Quicksort (Hoare/Lomuto) over Linear Memory
// ============================================================================

const QSORT_BUF_BASE: usize = 0x0100;

fn build_quicksort_module() -> Vec<u8> {
    let mut m = ModuleBuilder::new();
    let i32t = ValType::I32;
    m.add_memory(Some("mem"), 1, Some(1));

    // 0: partition(base: i32, lo: i32, hi: i32) -> i32 (Hoare partition with mid pivot)
    // locals: 0=base, 1=lo, 2=hi, 3=pivot, 4=i, 5=j, 6=tmp
    let fn_partition = 0u32;
    let idx_part = m.add_func(None, &[i32t, i32t, i32t], &[i32t], &[(4, i32t)], |f| {
        let (l_base, l_lo, l_hi, l_piv, l_i, l_j, l_tmp) = (0, 1, 2, 3, 4, 5, 6);

        let emit_elem_addr = |f: &mut wasm_encoder::Function, idx_local: u32| {
            f.instruction(&I::LocalGet(l_base));
            f.instruction(&I::LocalGet(idx_local));
            f.instruction(&I::I32Const(2));
            f.instruction(&I::I32Shl);
            f.instruction(&I::I32Add);
        };

        // pivot = arr[lo + ((hi - lo) >> 1)]
        f.instruction(&I::LocalGet(l_base));
        f.instruction(&I::LocalGet(l_lo));
        f.instruction(&I::LocalGet(l_hi));
        f.instruction(&I::LocalGet(l_lo));
        f.instruction(&I::I32Sub);
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32ShrS);
        f.instruction(&I::I32Add);
        f.instruction(&I::I32Const(2));
        f.instruction(&I::I32Shl);
        f.instruction(&I::I32Add);
        f.instruction(&I::I32Load(memarg(0, 2)));
        f.instruction(&I::LocalSet(l_piv));

        // i = lo - 1; j = hi + 1
        f.instruction(&I::LocalGet(l_lo));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Sub);
        f.instruction(&I::LocalSet(l_i));
        f.instruction(&I::LocalGet(l_hi));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Add);
        f.instruction(&I::LocalSet(l_j));

        f.instruction(&I::Loop(BlockType::Result(i32t)));
        // do { i += 1; } while (arr[i] < pivot);
        f.instruction(&I::Loop(BlockType::Empty));
        f.instruction(&I::LocalGet(l_i));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Add);
        f.instruction(&I::LocalSet(l_i));
        emit_elem_addr(f, l_i);
        f.instruction(&I::I32Load(memarg(0, 2)));
        f.instruction(&I::LocalGet(l_piv));
        f.instruction(&I::I32LtS);
        f.instruction(&I::BrIf(0));
        f.instruction(&I::End);

        // do { j -= 1; } while (arr[j] > pivot);
        f.instruction(&I::Loop(BlockType::Empty));
        f.instruction(&I::LocalGet(l_j));
        f.instruction(&I::I32Const(1));
        f.instruction(&I::I32Sub);
        f.instruction(&I::LocalSet(l_j));
        emit_elem_addr(f, l_j);
        f.instruction(&I::I32Load(memarg(0, 2)));
        f.instruction(&I::LocalGet(l_piv));
        f.instruction(&I::I32GtS);
        f.instruction(&I::BrIf(0));
        f.instruction(&I::End);

        // if i >= j { return j; }
        f.instruction(&I::LocalGet(l_i));
        f.instruction(&I::LocalGet(l_j));
        f.instruction(&I::I32GeS);
        f.instruction(&I::If(BlockType::Empty));
        f.instruction(&I::LocalGet(l_j));
        f.instruction(&I::Return);
        f.instruction(&I::End);

        // swap(arr[i], arr[j])
        emit_elem_addr(f, l_i);
        f.instruction(&I::I32Load(memarg(0, 2)));
        f.instruction(&I::LocalSet(l_tmp));

        emit_elem_addr(f, l_i);
        emit_elem_addr(f, l_j);
        f.instruction(&I::I32Load(memarg(0, 2)));
        f.instruction(&I::I32Store(memarg(0, 2)));

        emit_elem_addr(f, l_j);
        f.instruction(&I::LocalGet(l_tmp));
        f.instruction(&I::I32Store(memarg(0, 2)));

        f.instruction(&I::Br(0));
        f.instruction(&I::End);
    });
    assert_eq!(idx_part, fn_partition);

    // 1: quicksort(base: i32, lo: i32, hi: i32)
    let fn_qsort = 1u32;
    let idx_qsort = m.add_func(
        Some("quicksort"),
        &[i32t, i32t, i32t],
        &[],
        &[(1, i32t)],
        |f| {
            let (l_base, l_lo, l_hi, l_p) = (0, 1, 2, 3);
            f.instruction(&I::LocalGet(l_lo));
            f.instruction(&I::LocalGet(l_hi));
            f.instruction(&I::I32LtS);
            f.instruction(&I::If(BlockType::Empty));
            // p = partition(base, lo, hi)
            f.instruction(&I::LocalGet(l_base));
            f.instruction(&I::LocalGet(l_lo));
            f.instruction(&I::LocalGet(l_hi));
            f.instruction(&I::Call(fn_partition));
            f.instruction(&I::LocalSet(l_p));
            // quicksort(base, lo, p)
            f.instruction(&I::LocalGet(l_base));
            f.instruction(&I::LocalGet(l_lo));
            f.instruction(&I::LocalGet(l_p));
            f.instruction(&I::Call(fn_qsort));
            // quicksort(base, p + 1, hi)
            f.instruction(&I::LocalGet(l_base));
            f.instruction(&I::LocalGet(l_p));
            f.instruction(&I::I32Const(1));
            f.instruction(&I::I32Add);
            f.instruction(&I::LocalGet(l_hi));
            f.instruction(&I::Call(fn_qsort));
            f.instruction(&I::End);
        },
    );
    assert_eq!(idx_qsort, fn_qsort);

    m.finish()
}

pub fn run_workload_quicksort() -> usize {
    let mut log = SpecLog::new("wl_qsort");
    let mut vm = WasmRunner::instantiate(&build_quicksort_module());

    let prng_256: Vec<i32> = {
        let mut s = 0xdead_beefu64;
        (0..256)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 32) as u32) as i32
            })
            .collect()
    };

    let cases: &[(&str, Vec<i32>)] = &[
        ("single", vec![42]),
        (
            "extremes",
            vec![i32::MAX, 0, i32::MIN, -1, 1, i32::MIN, i32::MAX, -1],
        ),
        ("reverse_64", (0..64).rev().collect()),
        ("duplicates_64", (0..64).map(|i| (i % 7) - 3).collect()),
        ("prng_256", prng_256),
    ];

    for (name, input) in cases {
        let mut raw = Vec::with_capacity(input.len() * 4);
        for &v in input {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        vm.write_memory("mem", QSORT_BUF_BASE, &raw);
        vm.call_ok::<(i32, i32, i32), ()>(
            "quicksort",
            (QSORT_BUF_BASE as i32, 0, (input.len() as i32) - 1),
        );

        let out_bytes = vm.read_memory("mem", QSORT_BUF_BASE, input.len() * 4);
        let got: Vec<i32> = out_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();

        let mut expected = input.clone();
        expected.sort();
        assert_eq!(got, expected, "quicksort mismatch on `{name}`");

        let mut fnv = 0xcbf2_9ce4_8422_2325u64;
        for &v in &got {
            for b in v.to_le_bytes() {
                fnv ^= u64::from(b);
                fnv = fnv.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        let mid = got[got.len() / 2];
        log.trace(
            "qsort",
            &format!(
                "{name}:len={}:first={}:mid={mid}:last={}:fnv=0x{fnv:016x}",
                got.len(),
                got[0],
                got[got.len() - 1]
            ),
        );
    }

    log.finish()
}
