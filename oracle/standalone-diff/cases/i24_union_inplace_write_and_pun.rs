// Regression for union in-place field write & punning soundness:
//   1. `SetField` / `StoreThrough` on a multi-field union must clear stale sibling fields
//      and invalidate static `active_field` assumptions.
//   2. Reading the newly written field OR punning through an inactive field (including
//      the initially constructed field and sub-element reads like `s.u.pair[0]`) must match
//      native Rust bit reinterpretation.
//   3. Self-referencing writes (`u.wide = u.pair[0] as u64`) must evaluate RHS before
//      clearing sibling fields.

use std::hint::black_box;

#[repr(C)]
#[derive(Clone, Copy)]
union PairWide {
    pair: [u32; 2],
    wide: u64,
}

#[derive(Clone, Copy)]
struct Holder {
    u: PairWide,
    tag: u32,
}

#[inline(never)]
fn exercise_local(a: u32, b: u32, hi: u32, lo: u32) -> (u64, [u32; 2], u64, [u32; 2], u64) {
    let mut u = PairWide { pair: [a, b] };
    // Overwrite `wide` in place; reading `wide` must NOT punt to stale `pair`.
    u.wide = ((hi as u64) << 32) | (lo as u64);
    let r_wide = unsafe { u.wide };
    // Reading initial active field `pair` must dynamically pun from `wide`!
    let r_pun_pair = unsafe { u.pair };
    // Overwrite `pair` back; reading `wide` must dynamically pun from new `pair` (NOT stale `wide`!).
    u.pair = [a.wrapping_add(7), b.wrapping_add(9)];
    let r_pun_wide = unsafe { u.wide };
    // Self-referencing write: reads `pair[0]` before clearing `pair`.
    u.wide = unsafe { ((u.pair[1] as u64) << 32) | (u.pair[0] as u64) };
    let r_self_pair = unsafe { u.pair };
    let r_self_wide = unsafe { u.wide };
    (r_wide, r_pun_pair, r_pun_wide, r_self_pair, r_self_wide)
}

#[inline(never)]
fn exercise_struct(mut h: Holder, hi: u32, lo: u32) -> (u64, u32, u32, u64, u32) {
    h.u.wide = ((hi as u64) << 32) | (lo as u64);
    let w1 = unsafe { h.u.wide };
    let p0 = unsafe { h.u.pair[0] };
    let p1 = unsafe { h.u.pair[1] };
    let copy = h;
    h.u.pair = [p1.wrapping_add(3), p0.wrapping_add(5)];
    let w2 = unsafe { h.u.wide };
    let copy_p0 = unsafe { copy.u.pair[0] };
    (w1, p0, p1, w2, copy_p0)
}

pub fn show() {
    let loc = exercise_local(black_box(13), black_box(14), black_box(20), black_box(99));
    let h = Holder {
        u: PairWide {
            pair: [black_box(1), black_box(2)],
        },
        tag: black_box(42),
    };
    let st = exercise_struct(h, black_box(0x1234_5678), black_box(0x9abc_def0));
    println!("{loc:?} {st:?}");
}
