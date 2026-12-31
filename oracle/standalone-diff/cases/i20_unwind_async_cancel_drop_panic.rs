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

struct BombGuard {
    id: u32,
    explode: bool,
}

impl Drop for BombGuard {
    fn drop(&mut self) {
        LOG.with(|l| l.borrow_mut().push(self.id));
        if self.explode {
            self.explode = false;
            panic!("async cancel drop boom {}", self.id);
        }
    }
}

struct AlwaysPending;
impl Future for AlwaysPending {
    type Output = ();
    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
        Poll::Pending
    }
}

async fn suspended_with_bombs(obs: &mut i32) {
    let _g1 = BombGuard {
        id: 1,
        explode: false,
    };
    let _g2 = BombGuard {
        id: 2,
        explode: black_box(true),
    };
    let _g3 = BombGuard {
        id: 3,
        explode: false,
    };
    *obs += 100;
    AlwaysPending.await;
    *obs += 999;
}

pub fn show() {
    LOG.with(|l| l.borrow_mut().clear());
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);

    let mut obs = black_box(7i32);
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let mut fut = Box::pin(suspended_with_bombs(&mut obs));
        assert!(matches!(Pin::as_mut(&mut fut).poll(&mut cx), Poll::Pending));
        // Cancelling the suspended future drops _g3, then _g2 (which panics), and _g1 must still drop!
        drop(fut);
    }))
    .is_err();

    let drops = LOG.with(|l| l.borrow().clone());
    println!("{panicked} {obs} {drops:?}");
}
