//! The clone shim initializes an async closure one capture at a time.
//! Dropping the original before using its copy checks that the captures
//! survive independently. The token counts each closure's drop.

#![no_std]
#![no_main]

extern crate alloc;

#[path = "prelude.rs"]
mod prelude;
use prelude::*;

use alloc::string::String;
use core::cell::Cell;
use core::future::Future;
use core::pin::pin;
use core::task::{Context, Poll, Waker};

#[derive(Clone)]
struct Token<'a> {
    value: u32,
    drops: &'a Cell<u32>,
}

impl Token<'_> {
    fn get(&self) -> u32 {
        self.value
    }
}

impl Drop for Token<'_> {
    fn drop(&mut self) {
        self.drops.set(self.drops.get() + 1);
    }
}

fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
            return value;
        }
    }
}

#[inline(never)]
fn clone_value<T: Clone>(value: &T) -> T {
    value.clone()
}

#[unsafe(no_mangle)]
pub fn rust_entry() {
    let name = String::from("async");
    let more = String::from("abc");
    let measure = async move || name.len() + more.len();
    let copy = clone_value(&measure);
    print_usize(block_on(measure()));
    drop(measure);
    print_usize(block_on(copy()));
    print_usize(block_on(copy()));

    let drops = Cell::new(0);
    let token = Token {
        value: 7,
        drops: &drops,
    };
    // A method call captures the whole token, not just the `Copy` field a field read would.
    let read = async move || token.get() + 1;
    let again = clone_value(&read);
    print_u32(block_on(again()));
    drop(read);
    print_u32(drops.get());
    drop(again);
    print_u32(drops.get());
}
