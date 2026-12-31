use std::future::Future;
use std::hint::black_box;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

trait Step {
    fn step(self: Pin<&mut Self>) -> u32;
    fn read(&self) -> u32;
}

struct Machine {
    val: u32,
    note: String,
}

impl Step for Machine {
    fn step(self: Pin<&mut Self>) -> u32 {
        let this = self.get_mut();
        this.val += this.note.len() as u32;
        this.val
    }
    fn read(&self) -> u32 {
        self.val + self.note.len() as u32
    }
}

struct TwoStepFuture {
    remaining: u32,
    acc: u32,
}

impl Future for TwoStepFuture {
    type Output = u32;
    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<u32> {
        let this = self.get_mut();
        if this.remaining == 0 {
            Poll::Ready(this.acc)
        } else {
            this.remaining -= 1;
            this.acc += 10;
            Poll::Pending
        }
    }
}

fn noop_waker() -> Waker {
    unsafe fn clone(_: *const ()) -> RawWaker {
        RawWaker::new(std::ptr::null(), &VTABLE)
    }
    unsafe fn noop(_: *const ()) {}
    static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);
    unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) }
}

trait RawAct {
    fn eval(self: Rc<Self>, k: u32) -> u32;
}

struct RawOne(u32);
impl RawAct for RawOne {
    fn eval(self: Rc<Self>, k: u32) -> u32 {
        self.0 * 10 + k
    }
}

#[inline(never)]
fn make_pinned_future(n: u32) -> Pin<Box<dyn Future<Output = u32>>> {
    Box::pin(TwoStepFuture {
        remaining: n,
        acc: 5,
    })
}

pub fn show() {
    let mut fut = black_box(make_pinned_future(2));
    let waker = noop_waker();
    let mut cx = Context::from_waker(&waker);
    let mut polls = 0u32;
    let out = loop {
        polls += 1;
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            break v;
        }
    };

    let mut pb: Pin<Box<dyn Step>> = black_box(Box::pin(Machine {
        val: 10,
        note: String::from("ab"),
    }));
    let s1 = pb.as_mut().step();
    let s2 = pb.as_mut().step();

    let prc: Pin<Rc<dyn Step>> = black_box(Rc::pin(Machine {
        val: 20,
        note: String::from("xyz"),
    }));
    let parc: Pin<Arc<dyn Step>> = black_box(Arc::pin(Machine {
        val: 30,
        note: String::from("w"),
    }));

    let rc_raw: Rc<dyn RawAct> = Rc::new(RawOne(black_box(5)));
    let raw = Rc::into_raw(rc_raw);
    let recovered: Rc<dyn RawAct> = unsafe { Rc::from_raw(raw) };
    let raw_out = recovered.eval(3);

    println!(
        "{polls} {out} {s1} {s2} {} {} {raw_out}",
        prc.as_ref().read(),
        parc.as_ref().read()
    );
}
