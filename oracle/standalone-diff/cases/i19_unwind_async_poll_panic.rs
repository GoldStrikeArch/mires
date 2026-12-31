// panic: unwind

use std::cell::RefCell;
use std::future::Future;
use std::hint::black_box;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

thread_local! {
    static LOG: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

struct Guard(u32);
impl Drop for Guard {
    fn drop(&mut self) {
        LOG.with(|l| l.borrow_mut().push(self.0));
    }
}

struct YieldOnce(bool);
impl Future for YieldOnce {
    type Output = u32;
    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<u32> {
        if !self.0 {
            self.0 = true;
            Poll::Pending
        } else {
            Poll::Ready(7)
        }
    }
}

async fn work_then_panic(acc: &mut i32, explode: bool) -> i32 {
    let _g1 = Guard(1);
    *acc += 10;
    let tick = YieldOnce(false).await;
    let _g2 = Guard(2);
    *acc += tick as i32;
    if black_box(explode) {
        panic!("async poll boom");
    }
    *acc
}

pub fn show() {
    LOG.with(|l| l.borrow_mut().clear());
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);

    let mut acc = black_box(5i32);
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let mut fut = Box::pin(work_then_panic(&mut acc, true));
        let p1 = Pin::as_mut(&mut fut).poll(&mut cx);
        assert!(matches!(p1, Poll::Pending));
        let _p2 = Pin::as_mut(&mut fut).poll(&mut cx);
    }))
    .is_err();

    let drops = LOG.with(|l| l.borrow().clone());
    println!("{panicked} {acc} {drops:?}");
}
