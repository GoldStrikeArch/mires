use futures_executor::block_on;
use pin_project_lite::pin_project;
use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll};

pin_project! {
    #[project = StateProj]
    enum State<F1, F2> {
        First { #[pin] fut: F1, bonus: u32 },
        Second { #[pin] fut: F2 },
        Done,
    }
}

pin_project! {
    struct Instrumented<F> {
        #[pin]
        inner: F,
        polls: usize,
        drops: Rc<Cell<usize>>,
    }

    impl<F> PinnedDrop for Instrumented<F> {
        fn drop(this: Pin<&mut Self>) {
            let projected = this.project();
            projected.drops.set(projected.drops.get() + 1);
        }
    }
}

impl<F: Future> Future for Instrumented<F> {
    type Output = (F::Output, usize);

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.project();
        *this.polls += 1;
        match this.inner.poll(cx) {
            Poll::Ready(v) => Poll::Ready((v, *this.polls)),
            Poll::Pending => Poll::Pending,
        }
    }
}

struct YieldOnce(bool);

impl Future for YieldOnce {
    type Output = u32;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<u32> {
        if self.0 {
            Poll::Ready(7)
        } else {
            self.0 = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

impl<F1, F2> Future for State<F1, F2>
where
    F1: Future<Output = u32>,
    F2: Future<Output = u32>,
{
    type Output = u32;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<u32> {
        loop {
            let next = match self.as_mut().project() {
                StateProj::First { fut, bonus } => match fut.poll(cx) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(v) => v + *bonus,
                },
                StateProj::Second { fut } => match fut.poll(cx) {
                    Poll::Pending => return Poll::Pending,
                    Poll::Ready(v) => {
                        self.set(State::Done);
                        return Poll::Ready(v);
                    }
                },
                StateProj::Done => panic!("polled after completion"),
            };
            self.set(State::Done);
            return Poll::Ready(next);
        }
    }
}

#[test]
fn pin_project_struct_enum_and_pinned_drop() {
    let drops = Rc::new(Cell::new(0usize));
    let (val, polls) = block_on(Instrumented {
        inner: State::<YieldOnce, YieldOnce>::First {
            fut: YieldOnce(false),
            bonus: 35,
        },
        polls: 0,
        drops: Rc::clone(&drops),
    });
    assert_eq!(val, 42);
    assert_eq!(polls, 2);
    assert_eq!(drops.get(), 1);
}
