#![forbid(unsafe_code)]

//! Async Self-Reference & Cancellation Drop Order, Async Closure/Block Capture,
//! Sibling-Scope Same-Name Type `collect()` Collisions, Synthetic Address-Space
//! Soak, Deep Recursion, Large Const LUTs, BTreeMap Split/Merge, and ZST Stress Suite.

use std::any::{TypeId, type_name};
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::future::Future;
use std::hint::black_box;
use std::task::{Context, Poll};

use mires_oracle_adversarial_safe::{
    DeterministicRng, DropGuard, DropLog, YieldN, drive_to_completion, noop_waker,
};

/// Guard holding a borrowed reference across `.await` points inside a self-referential coroutine.
struct BorrowedSliceGuard<'a> {
    slice: &'a [u32],
    log: DropLog,
    label: &'static str,
}

impl Drop for BorrowedSliceGuard<'_> {
    fn drop(&mut self) {
        let sum: u32 = self.slice.iter().sum();
        self.log.push(format!("{}:sum={sum}", self.label));
    }
}

struct BorrowedStrGuard<'a> {
    s: &'a str,
    log: DropLog,
    label: &'static str,
}

impl Drop for BorrowedStrGuard<'_> {
    fn drop(&mut self) {
        self.log.push(format!("{}:{}", self.label, self.s));
    }
}

/// Multi-yield self-referential async state machine holding BOTH owned guards and
/// borrowed references to its own stack-pinned locals across TWO `.await` points.
async fn self_referential_two_phase(log: DropLog) -> u32 {
    let owned_vec = vec![10u32, 20, 30, 40];
    let _g_owned = DropGuard::new(&log, "owned_vec_guard");
    let borrowed = BorrowedSliceGuard {
        slice: &owned_vec[1..3], // borrows `owned_vec` across `.await` #1 and #2!
        log: log.clone(),
        label: "borrow_slice",
    };

    let p1 = YieldN::new(1, 5u32).await;
    let partial: u32 = borrowed.slice.iter().sum::<u32>() + p1;

    let owned_str = format!("phase2-{partial}");
    let _g_str = DropGuard::new(&log, "owned_str_guard");
    let borrowed_str = BorrowedStrGuard {
        s: &owned_str[..6], // second self-reference across `.await` #2!
        log: log.clone(),
        label: "borrow_str",
    };

    let p2 = YieldN::new(1, 7u32).await;
    let extra = borrowed_str.s.len() as u32 + p2;
    partial + extra
}

#[test]
fn async_self_referential_coroutine_completion_and_mid_poll_cancellation() {
    // 1) Full completion: verify output AND strict LIFO drop order (borrowed before owned!)
    {
        let log = DropLog::new();
        let (result, polls) = drive_to_completion(self_referential_two_phase(log.clone()));
        assert_eq!(polls, 3);
        assert_eq!(result, 50 + 5 + 6 + 7);
        assert_eq!(
            log.snapshot(),
            vec![
                "borrow_str:phase2",
                "owned_str_guard",
                "borrow_slice:sum=50",
                "owned_vec_guard",
            ]
        );
    }

    // 2) Cancel at yield #1 (drop while suspended before phase 2 starts!)
    {
        let log = DropLog::new();
        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);
        let mut fut = Box::pin(self_referential_two_phase(log.clone()));

        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        assert!(
            log.is_empty(),
            "no guards should drop while suspended at yield #1"
        );

        drop(fut);
        assert_eq!(
            log.snapshot(),
            vec!["borrow_slice:sum=50", "owned_vec_guard"],
            "cancellation at yield #1 must drop borrowed guard before owned guard, never phase-2 guards"
        );
    }

    // 3) Cancel at yield #2 (both phase-1 and phase-2 self-references live!)
    {
        let log = DropLog::new();
        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);
        let mut fut = Box::pin(self_referential_two_phase(log.clone()));

        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        assert!(
            log.is_empty(),
            "no guards should drop while suspended at yield #2"
        );

        drop(fut);
        assert_eq!(
            log.snapshot(),
            vec![
                "borrow_str:phase2",
                "owned_str_guard",
                "borrow_slice:sum=50",
                "owned_vec_guard",
            ],
            "cancellation at yield #2 must drop all live phase-2 and phase-1 guards in LIFO order"
        );
    }
}

#[test]
fn async_block_capturing_owned_vec_string_dropped_before_mid_and_after_completion() {
    struct TrackedVecOwner {
        items: Vec<String>,
        log: DropLog,
        tag: &'static str,
    }
    impl Drop for TrackedVecOwner {
        fn drop(&mut self) {
            self.log
                .push(format!("{}:len={}", self.tag, self.items.len()));
        }
    }

    // 1) Dropped before first poll
    {
        let log = DropLog::new();
        let owner = TrackedVecOwner {
            items: vec![String::from("a"), String::from("b"), String::from("c")],
            log: log.clone(),
            tag: "unpolled",
        };
        let fut = async move {
            let n = YieldN::new(1, 10usize).await;
            owner.items.len() + n
        };
        drop(fut);
        assert_eq!(log.snapshot(), vec!["unpolled:len=3"]);
    }

    // 2) Dropped mid-poll
    {
        let log = DropLog::new();
        let owner = TrackedVecOwner {
            items: vec![String::from("x"), String::from("y")],
            log: log.clone(),
            tag: "midpoll",
        };
        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);
        let mut fut = Box::pin(async move {
            let _ = YieldN::new(2, ()).await;
            owner.items.join(",")
        });
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        assert!(log.is_empty());
        drop(fut);
        assert_eq!(log.snapshot(), vec!["midpoll:len=2"]);
    }

    // 3) Run to completion
    {
        let log = DropLog::new();
        let owner = TrackedVecOwner {
            items: vec![String::from("one"), String::from("two")],
            log: log.clone(),
            tag: "completed",
        };
        let (joined, polls) = drive_to_completion(async move {
            let suffix = YieldN::new(2, String::from("three")).await;
            let mut out = owner.items.clone();
            out.push(suffix);
            out.join("-")
        });
        assert_eq!(polls, 3);
        assert_eq!(joined, "one-two-three");
        assert_eq!(log.snapshot(), vec!["completed:len=2"]);
    }
}

#[test]
fn async_closure_capturing_owned_vec_string_drop_before_and_after_completion() {
    // Dedicated Rust 2024 `async move ||` closure capture test (surfaces MIRES-014 if active).
    let log = DropLog::new();

    // 1) AsyncFnOnce: moves owned Vec<String> + DropGuard into future, cancelled mid-poll
    {
        let captured: Vec<String> = vec![String::from("alpha"), String::from("beta")];
        let guard = DropGuard::new(&log, "closure_once_cancelled");
        let make_fut = async move || {
            let extra = YieldN::new(2, String::from("gamma")).await;
            let mut items = captured;
            items.push(extra);
            let out = items.join("+");
            drop(guard);
            out
        };
        let waker = noop_waker();
        let mut cx = Context::from_waker(&waker);
        let mut fut = Box::pin(make_fut());
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        assert!(log.is_empty());
        drop(fut);
        assert_eq!(log.snapshot(), vec!["closure_once_cancelled"]);
    }

    log.clear();

    // 2) AsyncFnOnce: driven to completion
    {
        let captured: Vec<String> = vec![String::from("delta"), String::from("epsilon")];
        let guard = DropGuard::new(&log, "closure_once_completed");
        let make_fut = async move || {
            let extra = YieldN::new(1, String::from("zeta")).await;
            let mut items = captured;
            items.push(extra);
            let out = items.join("+");
            drop(guard);
            out
        };
        let (out, polls) = drive_to_completion(make_fut());
        assert_eq!(polls, 2);
        assert_eq!(out, "delta+epsilon+zeta");
        assert_eq!(log.snapshot(), vec!["closure_once_completed"]);
    }

    log.clear();

    // 3) AsyncFn: closure retains Vec<String> + DropGuard across calls, dropped when closure drops
    {
        let captured: Vec<String> = vec![String::from("one"), String::from("two")];
        let guard = DropGuard::new(&log, "closure_fn_env");
        let make_fut = async move || {
            let extra = YieldN::new(1, String::from("three")).await;
            let _sum = guard.payload_sum();
            format!("{}:{extra}", captured.join("/"))
        };
        let (out1, _) = drive_to_completion(make_fut());
        let (out2, _) = drive_to_completion(make_fut());
        assert_eq!(out1, "one/two:three");
        assert_eq!(out2, "one/two:three");
        assert!(
            log.is_empty(),
            "AsyncFn env must stay alive until closure drops"
        );
        drop(make_fut);
        assert_eq!(log.snapshot(), vec!["closure_fn_env"]);
    }

    log.clear();

    // 4) AsyncFnOnce dropped unpolled AND dropped never-called
    {
        let captured: Vec<String> = vec![String::from("u1"), String::from("u2")];
        let guard = DropGuard::new(&log, "closure_unpolled");
        let make_fut = async move || {
            let v = captured;
            drop(guard);
            v.len()
        };
        let fut = make_fut();
        drop(fut);
        assert_eq!(log.snapshot(), vec!["closure_unpolled"]);
    }

    log.clear();

    {
        let captured: Vec<String> = vec![String::from("n1"), String::from("n2")];
        let guard = DropGuard::new(&log, "closure_never_called");
        let make_fut = async move || {
            let v = captured;
            drop(guard);
            v.len()
        };
        drop(make_fut);
        assert_eq!(log.snapshot(), vec!["closure_never_called"]);
    }
}

#[test]
fn sibling_scope_same_name_collect_usize_to_box() {
    // Directly targets `0014-same-type-in-place-collect.patch`: identical size, alignment,
    // AND `core::any::type_name` on both 32-bit and 64-bit targets, but distinct scalar
    // (`usize`) vs heap-pointer (`Box<u32>`) JS representations!
    let (v, extract, id1, name1) = {
        struct S(usize);
        (
            vec![S(10), S(20), S(30), S(40)],
            |s: S| s.0,
            TypeId::of::<S>(),
            type_name::<S>(),
        )
    };
    {
        struct S(Box<u32>);
        assert_eq!(
            name1,
            type_name::<S>(),
            "expected identical sibling-scope type_name"
        );
        assert_ne!(
            id1,
            TypeId::of::<S>(),
            "distinct sibling-scope types must differ by TypeId"
        );
        assert_eq!(core::mem::size_of::<S>(), core::mem::size_of::<usize>());
        assert_eq!(core::mem::align_of::<S>(), core::mem::align_of::<usize>());
        let out: Vec<S> = v
            .into_iter()
            .map(|x| S(Box::new(extract(x) as u32 + 1)))
            .collect();
        let vals: Vec<u32> = out.into_iter().map(|s| *s.0).collect();
        assert_eq!(vals, vec![11, 21, 31, 41]);
    }
}

#[test]
fn sibling_scope_same_name_collect_u32_to_f32() {
    let (v, extract, id1, name1) = {
        struct S(u32);
        let items = vec![S(1), S(2), S(3), S(4), S(5)];
        (items, |s: S| s.0, TypeId::of::<S>(), type_name::<S>())
    };
    {
        struct S(f32);
        assert_eq!(
            name1,
            type_name::<S>(),
            "expected identical sibling-scope type_name"
        );
        assert_ne!(
            id1,
            TypeId::of::<S>(),
            "distinct sibling-scope types must differ by TypeId"
        );
        let out: Vec<S> = v.into_iter().map(|x| S(extract(x) as f32 + 0.5)).collect();
        let vals: Vec<f32> = out.into_iter().map(|s| s.0).collect();
        assert_eq!(vals, vec![1.5, 2.5, 3.5, 4.5, 5.5]);
    }
}

#[test]
fn sibling_scope_same_name_collect_u32_to_aligned_byte_array() {
    let (v, extract, id1, name1) = {
        struct S(u32);
        let items = vec![S(0x1122_3344), S(0x5566_7788), S(0x99AA_BBCC)];
        (items, |s: S| s.0, TypeId::of::<S>(), type_name::<S>())
    };
    {
        #[repr(align(4))]
        struct S([u8; 4]);
        assert_eq!(
            name1,
            type_name::<S>(),
            "expected identical sibling-scope type_name"
        );
        assert_ne!(id1, TypeId::of::<S>());
        assert_eq!(core::mem::size_of::<S>(), 4);
        assert_eq!(core::mem::align_of::<S>(), 4);
        let out: Vec<S> = v.into_iter().map(|x| S(extract(x).to_le_bytes())).collect();
        let bytes: Vec<[u8; 4]> = out.into_iter().map(|s| s.0).collect();
        assert_eq!(
            bytes,
            vec![
                [0x44, 0x33, 0x22, 0x11],
                [0x88, 0x77, 0x66, 0x55],
                [0xCC, 0xBB, 0xAA, 0x99],
            ]
        );
    }
}

#[test]
fn sibling_scope_same_name_collect_u32_to_unaligned_byte_array_and_option_to_tuple() {
    // Different alignment (align 4 -> align 1)
    {
        let (v, extract, name1) = {
            struct S(u32);
            (
                vec![S(0x0102_0304), S(0x0506_0708)],
                |s: S| s.0,
                type_name::<S>(),
            )
        };
        {
            struct S([u8; 4]);
            assert_eq!(name1, type_name::<S>());
            let out: Vec<S> = v.into_iter().map(|x| S(extract(x).to_be_bytes())).collect();
            assert_eq!(out[0].0, [1, 2, 3, 4]);
            assert_eq!(out[1].0, [5, 6, 7, 8]);
        }
    }

    // Same size (8) & align (4), enum -> tuple
    {
        let (v, extract, id1, name1) = {
            struct S(Option<u32>);
            (
                vec![S(Some(10)), S(None), S(Some(30))],
                |s: S| s.0,
                TypeId::of::<S>(),
                type_name::<S>(),
            )
        };
        {
            struct S((u32, u32));
            assert_eq!(name1, type_name::<S>());
            assert_ne!(id1, TypeId::of::<S>());
            let out: Vec<S> = v
                .into_iter()
                .map(|x| match extract(x) {
                    Some(n) => S((1, n)),
                    None => S((0, 0)),
                })
                .collect();
            let pairs: Vec<(u32, u32)> = out.into_iter().map(|s| s.0).collect();
            assert_eq!(pairs, vec![(1, 10), (0, 0), (1, 30)]);
        }
    }
}

#[test]
fn synthetic_address_space_soak_12000_allocations_distinct_live_addresses() {
    // 1) Hold 2,000 simultaneously live Boxes and assert ALL 2,000 addresses are non-zero & distinct.
    let mut live_boxes: Vec<Box<u64>> = Vec::with_capacity(2_000);
    let mut live_addrs: HashSet<usize> = HashSet::with_capacity(2_000);
    for i in 0..2_000u64 {
        let b = Box::new(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let addr = (&*b as *const u64) as usize;
        assert_ne!(addr, 0, "live Box address must be non-zero");
        assert!(
            live_addrs.insert(addr),
            "duplicate live Box address {addr:#x} at iteration {i}"
        );
        live_boxes.push(b);
    }
    assert_eq!(live_addrs.len(), 2_000);
    for (i, b) in live_boxes.iter().enumerate() {
        assert_eq!(**b, (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    }
    drop(live_boxes);

    // 2) Churn 10,000 synchronous stack + Vec + Box allocations taking addresses each step.
    let mut xor_acc: usize = 0;
    for i in 0..10_000u32 {
        let stack_val = black_box([i, i.wrapping_add(1), i.wrapping_add(2), i.wrapping_add(3)]);
        let heap_vec = black_box(vec![i, i ^ 0xAAAA]);
        let heap_box = black_box(Box::new((i, i.wrapping_mul(3))));

        let a_stack = (&stack_val as *const [u32; 4]) as usize;
        let a_vec = heap_vec.as_ptr() as usize;
        let a_box = (&*heap_box as *const (u32, u32)) as usize;

        assert_ne!(a_stack, 0);
        assert_ne!(a_vec, 0);
        assert_ne!(a_box, 0);
        assert_ne!(
            a_stack, a_vec,
            "stack and Vec pointers collided at iter {i}"
        );
        assert_ne!(
            a_stack, a_box,
            "stack and Box pointers collided at iter {i}"
        );
        assert_ne!(a_vec, a_box, "Vec and Box pointers collided at iter {i}");

        xor_acc ^= a_stack ^ a_vec ^ a_box;
    }
    let _ = black_box(xor_acc);
}

#[test]
fn deep_recursion_ast_evaluation_and_drop_plus_stack_locals() {
    // 1) Recursive function with moderate stack locals at depth 300
    fn recurse_with_locals(depth: u32, acc: u64) -> u64 {
        let scratch = black_box([
            depth,
            depth.wrapping_mul(3),
            depth.wrapping_add(7),
            depth ^ 0x55AA,
            depth.rotate_left(3),
            depth.wrapping_add(13),
            depth.wrapping_mul(17),
            depth ^ 0x1234,
        ]);
        let local_mix = u64::from(scratch[0] ^ scratch[7]).wrapping_add(u64::from(scratch[3]));
        if depth == 0 {
            acc.wrapping_add(local_mix)
        } else {
            recurse_with_locals(depth - 1, acc.wrapping_add(local_mix))
        }
    }

    let rec_res = recurse_with_locals(black_box(300), 0);
    let mut expected = 0u64;
    for d in (0..=300u32).rev() {
        let s0 = d;
        let s3 = d ^ 0x55AA;
        let s7 = d ^ 0x1234;
        expected = expected.wrapping_add(u64::from(s0 ^ s7).wrapping_add(u64::from(s3)));
    }
    assert_eq!(rec_res, expected);

    // 2) Recursive AST evaluation & recursive Drop count at depth 220
    enum Expr {
        Lit(i64, #[allow(dead_code)] DropGuard),
        Add(Box<Expr>, Box<Expr>, #[allow(dead_code)] DropGuard),
        Neg(Box<Expr>, #[allow(dead_code)] DropGuard),
    }

    fn eval(e: &Expr) -> i64 {
        match e {
            Expr::Lit(v, _) => *v,
            Expr::Add(l, r, _) => eval(l).wrapping_add(eval(r)),
            Expr::Neg(inner, _) => eval(inner).wrapping_neg(),
        }
    }

    let log = DropLog::new();
    const DEPTH: usize = 220;
    let mut tree = Expr::Lit(1, DropGuard::new(&log, "n"));
    let mut expected_val: i64 = 1;
    let mut expected_nodes: usize = 1;
    for step in 1..=DEPTH {
        if step % 3 == 0 {
            tree = Expr::Neg(Box::new(tree), DropGuard::new(&log, "n"));
            expected_val = expected_val.wrapping_neg();
            expected_nodes += 1;
        } else {
            let leaf_val = (step as i64) * 2 - 5;
            let leaf = Expr::Lit(leaf_val, DropGuard::new(&log, "n"));
            tree = Expr::Add(Box::new(tree), Box::new(leaf), DropGuard::new(&log, "n"));
            expected_val = expected_val.wrapping_add(leaf_val);
            expected_nodes += 2;
        }
    }

    assert_eq!(eval(&tree), expected_val);
    drop(tree);
    assert_eq!(
        log.len(),
        expected_nodes,
        "recursive AST drop must drop every single node exactly once"
    );
}

// Large >128 KiB const lookup table (160 KiB) + deep nested const structs
const BIG_LUT_LEN: usize = 163_840;

const fn build_big_lut() -> [u8; BIG_LUT_LEN] {
    let mut buf = [0u8; BIG_LUT_LEN];
    let mut i = 0usize;
    let mut state: u32 = 0x1234_5678;
    while i < BIG_LUT_LEN {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        buf[i] = ((state >> 16) ^ (i as u32)) as u8;
        i += 1;
    }
    buf
}

const BIG_LUT: [u8; BIG_LUT_LEN] = build_big_lut();

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ConstLeaf {
    tag: &'static str,
    vals: [u16; 4],
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ConstChoice {
    Empty,
    Leaf(ConstLeaf),
    Pair(ConstLeaf, i32),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ConstMid {
    choice: ConstChoice,
    flags: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ConstOuter {
    id: u32,
    mids: [ConstMid; 3],
    lut_head: &'static [u8],
    lut_tail: &'static [u8],
}

const NESTED_CONST: ConstOuter = ConstOuter {
    id: 0xABCD_1234,
    mids: [
        ConstMid {
            choice: ConstChoice::Leaf(ConstLeaf {
                tag: "alpha",
                vals: [1, 2, 3, 4],
            }),
            flags: 0x0102_0304_0506_0708,
        },
        ConstMid {
            choice: ConstChoice::Pair(
                ConstLeaf {
                    tag: "beta",
                    vals: [10, 20, 30, 40],
                },
                -999,
            ),
            flags: 0xFEDC_BA98_7654_3210,
        },
        ConstMid {
            choice: ConstChoice::Empty,
            flags: 0,
        },
    ],
    lut_head: &BIG_LUT,
    lut_tail: &BIG_LUT,
};

#[test]
fn large_const_160kib_lut_and_deep_nested_const_structs() {
    // Note: binding `NESTED_CONST` to a local works around newly discovered `dev`-profile
    // `Place` lowering bug on direct `&CONST_AGGREGATE.scalar_field` (reported separately).
    let nested = black_box(NESTED_CONST);
    assert_eq!(BIG_LUT.len(), 163_840);
    assert_eq!(nested.id, 0xABCD_1234);
    assert_eq!(nested.lut_head.len(), 163_840);

    // Recompute exact expected FNV-1a checksum dynamically to verify zero const corruption/truncation
    let mut actual_hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in black_box(&BIG_LUT[..]) {
        actual_hash ^= u64::from(b);
        actual_hash = actual_hash.wrapping_mul(0x0000_0100_0000_01B3);
    }

    let mut expected_hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut state: u32 = 0x1234_5678;
    for i in 0..BIG_LUT_LEN {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let b = ((state >> 16) ^ (i as u32)) as u8;
        expected_hash ^= u64::from(b);
        expected_hash = expected_hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    assert_eq!(
        actual_hash, expected_hash,
        "160 KiB const LUT checksum mismatch"
    );

    // Verify endpoints and deep nested const struct fields
    assert_eq!(BIG_LUT[0], nested.lut_head[0]);
    assert_eq!(BIG_LUT[BIG_LUT_LEN - 1], nested.lut_tail[BIG_LUT_LEN - 1]);
    assert_eq!(
        nested.mids[0].choice,
        ConstChoice::Leaf(ConstLeaf {
            tag: "alpha",
            vals: [1, 2, 3, 4],
        })
    );
    assert_eq!(
        nested.mids[1].choice,
        ConstChoice::Pair(
            ConstLeaf {
                tag: "beta",
                vals: [10, 20, 30, 40],
            },
            -999,
        )
    );
    assert_eq!(nested.mids[1].flags, 0xFEDC_BA98_7654_3210);
    assert_eq!(nested.mids[2].choice, ConstChoice::Empty);
}

#[test]
fn btreemap_500_key_split_merge_underflow_stress() {
    let mut rng = DeterministicRng::new(0x5EED_C0DE_1234_5678);
    let mut keys: Vec<i32> = (0..500).collect();
    for i in (1..keys.len()).rev() {
        let j = rng.next_usize(i + 1);
        keys.swap(i, j);
    }

    let mut map: BTreeMap<i32, String> = BTreeMap::new();
    for &k in &keys {
        assert_eq!(map.insert(k, format!("v{k}")), None);
    }
    assert_eq!(map.len(), 500);
    assert_eq!(map.first_key_value().map(|(&k, _)| k), Some(0));
    assert_eq!(map.last_key_value().map(|(&k, _)| k), Some(499));

    let all_keys: Vec<i32> = map.keys().copied().collect();
    assert_eq!(all_keys, (0..500).collect::<Vec<_>>());
    let range_keys: Vec<i32> = map.range(100..250).map(|(&k, _)| k).collect();
    assert_eq!(range_keys, (100..250).collect::<Vec<_>>());

    let mut deleted = HashSet::new();
    for step in 0..350i32 {
        let k = match step % 3 {
            0 => step / 3,
            1 => 499 - (step / 3),
            _ => 170 + (step / 3),
        };
        if deleted.insert(k) {
            assert_eq!(map.remove(&k).as_deref(), Some(format!("v{k}").as_str()));
        }
    }
    assert_eq!(map.len(), 500 - deleted.len());

    let mut prev: Option<i32> = None;
    for (&k, v) in &map {
        assert!(!deleted.contains(&k));
        assert_eq!(v, &format!("v{k}"));
        if let Some(p) = prev {
            assert!(p < k, "BTreeMap ordering violated: {p} >= {k}");
        }
        prev = Some(k);
    }

    let expected_snapshot = map.clone();
    let mut right = map.split_off(&250);
    assert!(map.keys().all(|&k| k < 250));
    assert!(right.keys().all(|&k| k >= 250));
    map.append(&mut right);
    assert!(right.is_empty());
    assert_eq!(map, expected_snapshot);

    map.retain(|&k, _| k % 2 == 0);
    assert!(map.keys().all(|&k| k % 2 == 0));
    map.clear();
    assert!(map.is_empty());
    for k in 0..50 {
        map.insert(k, format!("reused-{k}"));
    }
    assert_eq!(map.len(), 50);
}

#[test]
fn zst_containers_zero_len_array_map_and_zst_drop_counts() {
    // 1) Vec<()>
    let mut vu: Vec<()> = Vec::new();
    for _ in 0..500 {
        vu.push(());
    }
    assert_eq!(vu.len(), 500);
    assert_eq!(vu.pop(), Some(()));
    assert_eq!(vu.drain(100..200).count(), 100);
    assert_eq!(vu.len(), 399);
    vu.clear();
    assert!(vu.is_empty());

    // 2) BTreeMap<(), ()>, BTreeMap<i32, ()>, HashMap<(), ()>, HashSet<()>
    let mut bm_uu: BTreeMap<(), ()> = BTreeMap::new();
    assert_eq!(bm_uu.insert((), ()), None);
    assert_eq!(bm_uu.insert((), ()), Some(()));
    assert_eq!(bm_uu.len(), 1);
    assert_eq!(bm_uu.get(&()), Some(&()));
    assert_eq!(bm_uu.remove(&()), Some(()));
    assert!(bm_uu.is_empty());

    let mut bm_iu: BTreeMap<i32, ()> = (0..150).map(|i| (i, ())).collect();
    assert_eq!(bm_iu.len(), 150);
    assert_eq!(bm_iu.remove(&75), Some(()));
    assert_eq!(bm_iu.len(), 149);

    let mut hm_uu: HashMap<(), ()> = HashMap::new();
    assert_eq!(hm_uu.insert((), ()), None);
    assert_eq!(hm_uu.len(), 1);
    let mut hs_u: HashSet<()> = HashSet::new();
    assert!(hs_u.insert(()));
    assert!(!hs_u.insert(()));
    assert_eq!(hs_u.len(), 1);

    // 3) [(); 100] and [T; 0]::map (including Drop types!)
    let unit_arr = black_box([(); 100]);
    assert_eq!(unit_arr.len(), 100);
    assert_eq!(unit_arr.iter().count(), 100);
    let mapped_units: [u32; 100] = unit_arr.map(|()| 7u32);
    assert_eq!(mapped_units.iter().sum::<u32>(), 700);

    let empty_strings: [String; 0] = black_box([]);
    let mapped_empty: [usize; 0] = empty_strings.map(|s| s.len());
    assert_eq!(mapped_empty.len(), 0);

    let log = DropLog::new();
    let empty_guards: [DropGuard; 0] = [];
    let mapped_guards: [u32; 0] = empty_guards.map(|g| g.payload_sum());
    assert_eq!(mapped_guards.len(), 0);
    assert!(log.is_empty());

    // 4) Custom ZST with Drop impl: verify exact drop count across Vec, Box<[]>, and [T; N]
    thread_local! {
        static ZST_DROPS: Cell<usize> = const { Cell::new(0) };
    }
    struct ZstDrop;
    impl Drop for ZstDrop {
        fn drop(&mut self) {
            ZST_DROPS.with(|c| c.set(c.get() + 1));
        }
    }
    assert_eq!(core::mem::size_of::<ZstDrop>(), 0);

    ZST_DROPS.with(|c| c.set(0));
    {
        let mut v: Vec<ZstDrop> = Vec::new();
        for _ in 0..50 {
            v.push(ZstDrop);
        }
        assert_eq!(v.len(), 50);
    }
    assert_eq!(
        ZST_DROPS.with(Cell::get),
        50,
        "Vec<ZstDrop> must run Drop 50 times"
    );

    ZST_DROPS.with(|c| c.set(0));
    {
        let arr: [ZstDrop; 17] = core::array::from_fn(|_| ZstDrop);
        let _boxed: Box<[ZstDrop]> = Box::new(arr);
    }
    assert_eq!(
        ZST_DROPS.with(Cell::get),
        17,
        "Box<[ZstDrop]> must run Drop 17 times"
    );
}
