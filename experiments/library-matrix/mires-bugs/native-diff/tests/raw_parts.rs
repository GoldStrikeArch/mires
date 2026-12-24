//! A pointer result must not hide the callee's mutation of a Vec's length.
#![forbid(unsafe_code)]

use std::hint::black_box;

#[inline(never)]
fn clear_pointer(v: &mut Vec<u32>) -> *const u32 {
    v.clear();
    v.as_ptr()
}

#[inline(never)]
fn clear_regular(v: &mut Vec<u32>) {
    v.clear();
}

#[inline(never)]
fn forwarded_pointer(v: &mut Vec<u32>) {
    black_box(clear_pointer(v));
}

#[inline(never)]
fn pointer_case(v: &mut Vec<u32>) -> usize {
    let before = v.len();
    let pointer = clear_pointer(v);
    let after = v.len();
    black_box(pointer);
    before * 10 + after
}

#[inline(never)]
fn regular_case(v: &mut Vec<u32>) -> usize {
    let before = v.len();
    clear_regular(v);
    before * 10 + v.len()
}

#[inline(never)]
fn transitive_case(v: &mut Vec<u32>) -> usize {
    let before = v.len();
    forwarded_pointer(v);
    before * 10 + v.len()
}

#[inline(never)]
fn guard_case(v: &mut Vec<u32>, i: usize) -> usize {
    if i < v.len() {
        clear_pointer(v);
        if i < v.len() {
            1
        } else {
            2
        }
    } else {
        3
    }
}

#[test]
fn length_after_clear() {
    for n in [0, 1, 3, 8] {
        for mode in 0..4 {
            let mut v = vec![42; n];
            let answer = match mode {
                0 => regular_case(&mut v),
                1 => pointer_case(&mut v),
                2 => transitive_case(&mut v),
                _ => guard_case(&mut v, 0),
            };
            println!("{n} {mode} {answer}");
        }
    }
}
