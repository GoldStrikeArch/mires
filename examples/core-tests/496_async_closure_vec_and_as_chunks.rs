//! Regression pinning `MIRES-014` and `MIRES-015`:
//! - Dropping unpolled, suspended, and completed async closures / async blocks that capture
//!   `Vec<u32>` and `Vec<String>` (including `truncate` and `clear`).
//! - `as_chunks`, `as_chunks_mut`, `as_flattened`, `as_flattened_mut`, and slicing on `Vec<u8>`
//!   and `Vec<[u8; 3]>`.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::future::Future;
use core::hint::black_box;
use core::pin::{pin, Pin};
use core::task::{Context, Poll, Waker};

struct YieldOnce(bool);

impl Future for YieldOnce {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
        if self.0 {
            Poll::Ready(())
        } else {
            self.0 = true;
            Poll::Pending
        }
    }
}

#[inline(never)]
fn test_async_closure_vec_drops() -> u32 {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);

    // 1. FnMut async closure suspended across `.await`, then dropped.
    let mut v1: Vec<u32> = black_box(vec![1, 2, 3, 4]);
    let mut v2: Vec<String> = black_box(vec![String::from("hello"), String::from("world")]);
    let mut f = async move || {
        v1.push(5);
        v2.push(String::from("!"));
        YieldOnce(false).await;
        v1.clear();
        v2.truncate(1);
        v1.len() + v2.len()
    };
    {
        let mut fut = pin!(f());
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
    }
    drop(f);

    // 2. FnOnce async closure moving `Vec<u32>` and `Vec<String>`, dropped while suspended.
    let v_once_1: Vec<u32> = black_box(vec![9, 8, 7]);
    let v_once_2: Vec<String> = black_box(vec![String::from("one"), String::from("two")]);
    let f_once = async move || {
        let mut a = v_once_1;
        let mut b = v_once_2;
        a.push(6);
        YieldOnce(false).await;
        b.clear();
        a.len() + b.len()
    };
    {
        let mut fut = pin!(f_once());
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
    }

    // 3. Unpolled async closure dropped directly.
    let v_unused: Vec<u32> = black_box(vec![11, 22, 33]);
    let f_unused = async move || v_unused.len();
    drop(f_unused);

    // 4. Async closure resumed to completion after yielding.
    let mut v3: Vec<u32> = black_box(vec![10, 20, 30]);
    let mut v4: Vec<String> = black_box(vec![
        String::from("a"),
        String::from("b"),
        String::from("c"),
    ]);
    let mut f2 = async move || {
        v3.truncate(2);
        v4.truncate(2);
        YieldOnce(false).await;
        let sum: u32 = v3.iter().sum();
        v3.clear();
        v4.clear();
        sum + v4.len() as u32
    };
    let res = {
        let mut fut2 = pin!(f2());
        assert!(matches!(fut2.as_mut().poll(&mut cx), Poll::Pending));
        match fut2.as_mut().poll(&mut cx) {
            Poll::Ready(v) => v,
            Poll::Pending => panic!("expected completion"),
        }
    };
    drop(f2);
    res
}

#[inline(never)]
fn test_as_chunks_and_triples() -> u32 {
    let mut bytes: Vec<u8> = black_box(vec![1, 2, 3, 4, 5, 6, 7]);
    let (chunks, rem) = bytes.as_chunks::<3>();
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0], [1, 2, 3]);
    assert_eq!(chunks[1], [4, 5, 6]);
    assert_eq!(rem, &[7]);

    let (mchunks, mrem) = bytes.as_chunks_mut::<3>();
    mchunks[1][1] = 55;
    mrem[0] = 77;
    assert_eq!(bytes[4], 55);
    assert_eq!(bytes[6], 77);

    let mut triples: Vec<[u8; 3]> = black_box(vec![
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
        [10, 11, 12],
        [13, 14, 15],
    ]);
    let slice: &[[u8; 3]] = &triples;
    assert_eq!(slice[2], [7, 8, 9]);
    let (pairs, rem3) = slice.as_chunks::<2>();
    assert_eq!(pairs.len(), 2);
    assert_eq!(pairs[0], [[1, 2, 3], [4, 5, 6]]);
    assert_eq!(pairs[1], [[7, 8, 9], [10, 11, 12]]);
    assert_eq!(rem3, &[[13, 14, 15]]);

    let (mpairs, mrem3) = triples.as_chunks_mut::<2>();
    mpairs[0][1][2] = 66;
    mrem3[0][0] = 99;
    assert_eq!(triples[1], [4, 5, 66]);
    assert_eq!(triples[4], [99, 14, 15]);

    let flat = triples.as_flattened();
    assert_eq!(flat.len(), 15);
    assert_eq!(flat[5], 66);
    assert_eq!(flat[12], 99);

    let flat_mut = triples.as_flattened_mut();
    flat_mut[0] = 42;
    assert_eq!(triples[0][0], 42);

    triples[0][0] as u32 + triples[1][2] as u32 + triples[4][0] as u32
}

#[no_mangle]
pub extern "C" fn rust_entry() {
    assert_eq!(test_async_closure_vec_drops(), 30);
    assert_eq!(test_as_chunks_and_triples(), 207);
    print_u32(496);
}
