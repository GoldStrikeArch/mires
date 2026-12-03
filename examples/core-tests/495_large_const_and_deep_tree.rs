//! Regression for raised constant-encoder ceilings (`backend/src/jir/encode/constant.rs`):
//! - `MAX_CONST_MEMORY_BYTES` raised from 1 MiB to 16 MiB (verified with a 1.5 MiB const blob).
//! - `MAX_CONST_TREE_DEPTH` raised from 64 to 256 (verified with an 80-level deep const tree).

#![no_std]
#![no_main]

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use core::hint::black_box;

const BIG_LEN: usize = 1_572_864; // 1.5 MiB (> 1 MiB previous limit)

const BIG_BLOB: [u8; BIG_LEN] = {
    let mut buf = [0u8; BIG_LEN];
    buf[0] = 0x11;
    buf[1] = 0x22;
    buf[524_288] = 0x33;
    buf[1_048_576] = 0x44;
    buf[BIG_LEN - 2] = 0x55;
    buf[BIG_LEN - 1] = 0x66;
    buf
};

struct Node {
    val: u32,
    next: Option<&'static Node>,
}

const fn make_chain<const N: usize>() -> &'static Node {
    // 40 `Node` hops -> each hop crosses `Node` -> `Option<&Node>` -> `&Node` (> 80 tree levels).
    const L0: Node = Node { val: 1, next: None };
    const L1: Node = Node {
        val: 1,
        next: Some(&L0),
    };
    const L2: Node = Node {
        val: 1,
        next: Some(&L1),
    };
    const L3: Node = Node {
        val: 1,
        next: Some(&L2),
    };
    const L4: Node = Node {
        val: 1,
        next: Some(&L3),
    };
    const L5: Node = Node {
        val: 1,
        next: Some(&L4),
    };
    const L6: Node = Node {
        val: 1,
        next: Some(&L5),
    };
    const L7: Node = Node {
        val: 1,
        next: Some(&L6),
    };
    const L8: Node = Node {
        val: 1,
        next: Some(&L7),
    };
    const L9: Node = Node {
        val: 1,
        next: Some(&L8),
    };
    const L10: Node = Node {
        val: 1,
        next: Some(&L9),
    };
    const L11: Node = Node {
        val: 1,
        next: Some(&L10),
    };
    const L12: Node = Node {
        val: 1,
        next: Some(&L11),
    };
    const L13: Node = Node {
        val: 1,
        next: Some(&L12),
    };
    const L14: Node = Node {
        val: 1,
        next: Some(&L13),
    };
    const L15: Node = Node {
        val: 1,
        next: Some(&L14),
    };
    const L16: Node = Node {
        val: 1,
        next: Some(&L15),
    };
    const L17: Node = Node {
        val: 1,
        next: Some(&L16),
    };
    const L18: Node = Node {
        val: 1,
        next: Some(&L17),
    };
    const L19: Node = Node {
        val: 1,
        next: Some(&L18),
    };
    const L20: Node = Node {
        val: 1,
        next: Some(&L19),
    };
    const L21: Node = Node {
        val: 1,
        next: Some(&L20),
    };
    const L22: Node = Node {
        val: 1,
        next: Some(&L21),
    };
    const L23: Node = Node {
        val: 1,
        next: Some(&L22),
    };
    const L24: Node = Node {
        val: 1,
        next: Some(&L23),
    };
    const L25: Node = Node {
        val: 1,
        next: Some(&L24),
    };
    const L26: Node = Node {
        val: 1,
        next: Some(&L25),
    };
    const L27: Node = Node {
        val: 1,
        next: Some(&L26),
    };
    const L28: Node = Node {
        val: 1,
        next: Some(&L27),
    };
    const L29: Node = Node {
        val: 1,
        next: Some(&L28),
    };
    const L30: Node = Node {
        val: 1,
        next: Some(&L29),
    };
    const L31: Node = Node {
        val: 1,
        next: Some(&L30),
    };
    const L32: Node = Node {
        val: 1,
        next: Some(&L31),
    };
    const L33: Node = Node {
        val: 1,
        next: Some(&L32),
    };
    const L34: Node = Node {
        val: 1,
        next: Some(&L33),
    };
    const L35: Node = Node {
        val: 1,
        next: Some(&L34),
    };
    const L36: Node = Node {
        val: 1,
        next: Some(&L35),
    };
    const L37: Node = Node {
        val: 1,
        next: Some(&L36),
    };
    const L38: Node = Node {
        val: 1,
        next: Some(&L37),
    };
    const L39: Node = Node {
        val: 1,
        next: Some(&L38),
    };
    let _ = N;
    &L39
}

#[no_mangle]
pub extern "C" fn rust_entry() {
    let blob: &[u8] = black_box(&BIG_BLOB);
    assert_eq!(blob.len(), BIG_LEN);
    assert_eq!(blob[0], 0x11);
    assert_eq!(blob[1], 0x22);
    assert_eq!(blob[524_288], 0x33);
    assert_eq!(blob[1_048_576], 0x44);
    assert_eq!(blob[BIG_LEN - 2], 0x55);
    assert_eq!(blob[BIG_LEN - 1], 0x66);
    assert_eq!(blob[123_456], 0);

    let mut cur: Option<&Node> = Some(black_box(make_chain::<40>()));
    let mut sum = 0u32;
    while let Some(node) = cur {
        sum += node.val;
        cur = node.next;
    }
    assert_eq!(sum, 40);

    print_u32(495);
}
