//! Rust 2024 & advanced safe-Rust corner-case differential tests:
//! - Rust 2024 temporary drop order (`if let` before `else`, block tail-expr temporaries, `while let`)
//! - Async closures (`async ||`, `async move ||`) & Async Fn In Traits (AFIT / RPITIT) + drop on cancel
//! - `Pin` (`core::pin::pin!`, `Box::pin`, `!Unpin` `PhantomPinned`, `Pin::set`)
//! - Complex const generics (`const R: usize, const C: usize`, `char`, `bool`, assoc consts, matmul)
//! - `#[track_caller]` through `dyn Trait`, closures, generics, and `catch_unwind`
//! - `let ... else` diverging drop order, `ControlFlow::try_fold`, and deep transparent/niche enums

#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::future::Future;
use std::marker::PhantomPinned;
use std::num::NonZeroU32;
use std::ops::ControlFlow;
use std::panic::{AssertUnwindSafe, Location, catch_unwind};
use std::pin::{Pin, pin};
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

// ---------------------------------------------------------------------------
// Shared drop-order logger and manual async executor
// ---------------------------------------------------------------------------

struct DropTag {
    id: &'static str,
    log: Rc<RefCell<Vec<&'static str>>>,
}

impl DropTag {
    fn new(log: &Rc<RefCell<Vec<&'static str>>>, id: &'static str) -> Self {
        Self {
            id,
            log: Rc::clone(log),
        }
    }

    fn val(&self) -> Option<i32> {
        None
    }

    fn some_val(&self, v: i32) -> Option<i32> {
        Some(v)
    }
}

impl Drop for DropTag {
    fn drop(&mut self) {
        self.log.borrow_mut().push(self.id);
    }
}

fn block_on<F: Future>(fut: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut = pin!(fut);
    let mut polls = 0usize;
    loop {
        polls += 1;
        assert!(polls < 10_000, "future did not resolve within poll budget");
        if let Poll::Ready(out) = fut.as_mut().poll(&mut cx) {
            return out;
        }
    }
}

struct YieldSteps {
    _pin: PhantomPinned,
}

impl YieldSteps {
    fn new() -> Self {
        Self {
            _pin: PhantomPinned,
        }
    }
}

impl Future for YieldSteps {
    type Output = i32;

    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        // Safe without `unsafe`: delegate inner counter via `RefCell` below when `!Unpin`,
        // or use an `Unpin` wrapper; here `YieldSteps` itself is `!Unpin`, so let's test
        // `RefCell`-backed `!Unpin` interior mutability through `Pin::as_ref`!
        let _ = self;
        Poll::Ready(0)
    }
}

struct PinnedCountdown {
    remaining: RefCell<usize>,
    value: i32,
    log: Rc<RefCell<Vec<&'static str>>>,
    tag: &'static str,
    _pin: PhantomPinned,
}

impl PinnedCountdown {
    fn new(
        remaining: usize,
        value: i32,
        log: &Rc<RefCell<Vec<&'static str>>>,
        tag: &'static str,
    ) -> Self {
        Self {
            remaining: RefCell::new(remaining),
            value,
            log: Rc::clone(log),
            tag,
            _pin: PhantomPinned,
        }
    }
}

impl Future for PinnedCountdown {
    type Output = i32;

    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.as_ref().get_ref();
        let mut rem = this.remaining.borrow_mut();
        if *rem == 0 {
            this.log.borrow_mut().push(this.tag);
            Poll::Ready(this.value)
        } else {
            *rem -= 1;
            Poll::Pending
        }
    }
}

impl Drop for PinnedCountdown {
    fn drop(&mut self) {
        self.log.borrow_mut().push("drop_countdown");
    }
}

// ---------------------------------------------------------------------------
// 1. Rust 2024 temporary drop order
// ---------------------------------------------------------------------------

#[test]
fn ui_rust2024_if_let_drops_temporary_before_else_branch() {
    // In Rust 2024 (RFC 3606), temporaries created in the `if let` scrutinee drop BEFORE
    // entering the `else` branch (whereas in Rust 2021 they dropped after `else`).
    let log = Rc::new(RefCell::new(Vec::new()));
    let res = if let Some(x) = DropTag::new(&log, "scrutinee_temp").val() {
        log.borrow_mut().push("then");
        x
    } else {
        log.borrow_mut().push("else");
        42
    };
    assert_eq!(res, 42);
    assert_eq!(*log.borrow(), vec!["scrutinee_temp", "else"]);

    // When `if let` matches, the scrutinee temporary still lives until the end of the `then` arm.
    let log2 = Rc::new(RefCell::new(Vec::new()));
    let res2 = if let Some(x) = DropTag::new(&log2, "scrutinee_match").some_val(7) {
        log2.borrow_mut().push("then");
        x + 1
    } else {
        log2.borrow_mut().push("else");
        0
    };
    assert_eq!(res2, 8);
    assert_eq!(*log2.borrow(), vec!["then", "scrutinee_match"]);
}

#[test]
fn ui_rust2024_tail_expr_temporary_drops_before_block_locals() {
    // In Rust 2024, temporaries in a block/function tail expression are dropped BEFORE the
    // block's local variables (reversing Rust 2021's behavior).
    let log = Rc::new(RefCell::new(Vec::new()));
    let result = {
        let _local_a = DropTag::new(&log, "local_a");
        let _local_b = DropTag::new(&log, "local_b");
        let pick = |t: DropTag| -> i32 {
            t.log.borrow_mut().push("inside_call");
            99
        };
        pick(DropTag::new(&log, "tail_temp")) + 1
    };
    assert_eq!(result, 100);
    assert_eq!(
        *log.borrow(),
        vec!["inside_call", "tail_temp", "local_b", "local_a"]
    );

    // Also verify tail expression returning a derived value from a temporary via method call.
    let log2 = Rc::new(RefCell::new(Vec::new()));
    fn helper(log: &Rc<RefCell<Vec<&'static str>>>) -> i32 {
        let _outer = DropTag::new(log, "fn_local");
        DropTag::new(log, "fn_tail_temp").some_val(12).unwrap()
    }
    assert_eq!(helper(&log2), 12);
    assert_eq!(*log2.borrow(), vec!["fn_tail_temp", "fn_local"]);
}

#[test]
fn ui_rust2024_while_let_and_match_guard_drop_order() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut n = 2;
    let make_next = |step: i32| -> (DropTag, Option<i32>) {
        let tag = match step {
            2 => "iter_2",
            1 => "iter_1",
            _ => "iter_end",
        };
        let v = if step > 0 { Some(step * 10) } else { None };
        (DropTag::new(&log, tag), v)
    };
    let mut acc = 0;
    while let (_guard, Some(v)) = make_next(n) {
        log.borrow_mut().push("body");
        acc += v;
        n -= 1;
    }
    log.borrow_mut().push("after_while");
    assert_eq!(acc, 30);
    assert_eq!(
        *log.borrow(),
        vec![
            "body",
            "iter_2",
            "body",
            "iter_1",
            "iter_end",
            "after_while"
        ]
    );

    // Match with failing guard followed by fallback arm + panic unwind order.
    let log2 = Rc::new(RefCell::new(Vec::new()));
    let picked = match DropTag::new(&log2, "match_scrut").some_val(5) {
        Some(v)
            if {
                let _g = DropTag::new(&log2, "guard_temp");
                v > 10
            } =>
        {
            0
        }
        Some(v) => {
            log2.borrow_mut().push("arm2");
            v * 3
        }
        None => -1,
    };
    assert_eq!(picked, 15);
    assert_eq!(*log2.borrow(), vec!["guard_temp", "arm2", "match_scrut"]);
}

// ---------------------------------------------------------------------------
// 2. Async closures (`async ||`, `async move ||`), AFIT / RPITIT, cancellation
// ---------------------------------------------------------------------------

trait AsyncComputer {
    async fn compute(&self, x: i32) -> i32;
    fn compute_rpitit(&self, x: i32) -> impl Future<Output = i32>;
}

struct ScaledComputer {
    factor: i32,
    log: Rc<RefCell<Vec<&'static str>>>,
}

impl AsyncComputer for ScaledComputer {
    async fn compute(&self, x: i32) -> i32 {
        let _g = DropTag::new(&self.log, "afit_guard");
        let a = PinnedCountdown::new(2, x * self.factor, &self.log, "afit_ready").await;
        a + 1
    }

    fn compute_rpitit(&self, x: i32) -> impl Future<Output = i32> {
        let factor = self.factor;
        let log = Rc::clone(&self.log);
        async move {
            let _g = DropTag::new(&log, "rpitit_guard");
            let a = PinnedCountdown::new(1, x + factor, &log, "rpitit_ready").await;
            a * 2
        }
    }
}

async fn run_generic_afit<C: AsyncComputer>(c: &C, input: i32) -> i32 {
    let first = c.compute(input).await;
    let second = c.compute_rpitit(first).await;
    first + second
}

#[test]
fn ui_async_closures_and_afit_with_drop_order() {
    let log = Rc::new(RefCell::new(Vec::new()));

    // Borrowing async closure (`async ||`) called multiple times.
    let base = 10;
    let add_async = async |delta: i32| -> i32 {
        let _local = DropTag::new(&log, "closure_local");
        let v = PinnedCountdown::new(2, base + delta, &log, "closure_ready").await;
        v * 2
    };
    let r1 = block_on(add_async(5));
    let r2 = block_on(add_async(7));
    assert_eq!(r1, 30);
    assert_eq!(r2, 34);
    assert_eq!(
        *log.borrow(),
        vec![
            "closure_ready",
            "drop_countdown",
            "closure_local",
            "closure_ready",
            "drop_countdown",
            "closure_local",
        ]
    );

    // Owning `async move ||` closure capturing DropTag.
    let log2 = Rc::new(RefCell::new(Vec::new()));
    let log2_closure = Rc::clone(&log2);
    let moved_tag = DropTag::new(&log2, "captured_env");
    let moved_closure = async move |k: i32| -> i32 {
        let _inner = DropTag::new(&log2_closure, "moved_inner");
        let _ = moved_tag.some_val(k);
        PinnedCountdown::new(1, k + 100, &log2_closure, "moved_ready").await
    };
    assert_eq!(block_on(moved_closure(23)), 123);
    drop(moved_closure);
    assert_eq!(
        *log2.borrow(),
        vec![
            "moved_ready",
            "drop_countdown",
            "moved_inner",
            "captured_env",
        ]
    );

    // AFIT + RPITIT generic call.
    let log3 = Rc::new(RefCell::new(Vec::new()));
    let comp = ScaledComputer {
        factor: 3,
        log: Rc::clone(&log3),
    };
    // compute(4) = 4*3 + 1 = 13; compute_rpitit(13) = (13+3)*2 = 32; sum = 45.
    assert_eq!(block_on(run_generic_afit(&comp, 4)), 45);
    assert_eq!(
        *log3.borrow(),
        vec![
            "afit_ready",
            "drop_countdown",
            "afit_guard",
            "rpitit_ready",
            "drop_countdown",
            "rpitit_guard",
        ]
    );
}

#[test]
fn ui_async_closure_cancellation_drops_live_locals_across_await() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);

    let make_fut = async || -> i32 {
        let _a = DropTag::new(&log, "live_before_await");
        let v = PinnedCountdown::new(5, 77, &log, "never_ready").await;
        let _b = DropTag::new(&log, "never_constructed");
        v
    };

    {
        let mut fut = pin!(make_fut());
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        assert!(matches!(fut.as_mut().poll(&mut cx), Poll::Pending));
        // Drop `fut` while suspended at `.await`!
    }
    assert_eq!(*log.borrow(), vec!["drop_countdown", "live_before_await"]);
}

// ---------------------------------------------------------------------------
// 3. `Pin` (`pin!`, `Box::pin`, `!Unpin`, `Pin::set`)
// ---------------------------------------------------------------------------

#[test]
fn ui_pin_macro_box_pin_and_pin_set() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);

    // Stack-pinned `!Unpin` future via `core::pin::pin!`.
    let mut stack_fut = pin!(PinnedCountdown::new(2, 11, &log, "stack_pin"));
    assert!(matches!(stack_fut.as_mut().poll(&mut cx), Poll::Pending));
    assert!(matches!(stack_fut.as_mut().poll(&mut cx), Poll::Pending));
    assert_eq!(stack_fut.as_mut().poll(&mut cx), Poll::Ready(11));

    // Heap-pinned `!Unpin` trait object via `Box::pin`.
    let mut boxed_fut: Pin<Box<dyn Future<Output = i32>>> =
        Box::pin(PinnedCountdown::new(1, 22, &log, "box_pin"));
    assert!(matches!(boxed_fut.as_mut().poll(&mut cx), Poll::Pending));
    assert_eq!(boxed_fut.as_mut().poll(&mut cx), Poll::Ready(22));
    drop(boxed_fut);

    // `Pin::set` replaces the value in-place and runs Drop on the previous value.
    let mut slot = Box::pin(DropTag::new(&log, "pin_first"));
    slot.as_mut().set(DropTag::new(&log, "pin_second"));
    assert_eq!(slot.as_ref().id, "pin_second");
    drop(slot);

    // Ensure `YieldSteps` dummy poll also exercises `!Unpin` type.
    let mut dummy = pin!(YieldSteps::new());
    assert_eq!(dummy.as_mut().poll(&mut cx), Poll::Ready(0));

    assert_eq!(
        *log.borrow(),
        vec![
            "stack_pin",
            "box_pin",
            "drop_countdown",
            "pin_first",
            "pin_second",
        ]
    );
}

// ---------------------------------------------------------------------------
// 4. Complex const generics (`usize`, `char`, `bool`, assoc consts, matmul)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct SmallMat<T, const R: usize, const C: usize> {
    data: [[T; C]; R],
}

impl<T: Copy + Default, const R: usize, const C: usize> SmallMat<T, R, C> {
    const CELLS: usize = R * C;

    fn from_fn<F: FnMut(usize, usize) -> T>(mut f: F) -> Self {
        let mut data = [[T::default(); C]; R];
        for (r, row) in data.iter_mut().enumerate() {
            for (c, slot) in row.iter_mut().enumerate() {
                *slot = f(r, c);
            }
        }
        Self { data }
    }

    fn transpose(&self) -> SmallMat<T, C, R> {
        SmallMat::from_fn(|r, c| self.data[c][r])
    }
}

impl<const R: usize, const K: usize> SmallMat<i64, R, K> {
    fn matmul<const C: usize>(&self, rhs: &SmallMat<i64, K, C>) -> SmallMat<i64, R, C> {
        SmallMat::from_fn(|r, c| {
            let mut sum = 0i64;
            for k in 0..K {
                sum += self.data[r][k] * rhs.data[k][c];
            }
            sum
        })
    }
}

struct TaggedBuf<const TAG: char, const ACTIVE: bool, const N: usize> {
    elems: [i32; N],
}

impl<const TAG: char, const ACTIVE: bool, const N: usize> TaggedBuf<TAG, ACTIVE, N> {
    fn describe(&self) -> (char, bool, usize, i32) {
        let sum: i32 = if ACTIVE { self.elems.iter().sum() } else { 0 };
        (TAG, ACTIVE, N, sum)
    }
}

#[test]
fn ui_complex_const_generics_matmul_transpose_and_char_bool() {
    let a = SmallMat::<i64, 2, 3>::from_fn(|r, c| (r * 3 + c + 1) as i64);
    let b = SmallMat::<i64, 3, 2>::from_fn(|r, c| ((r + 1) * 10 + c) as i64);
    assert_eq!(SmallMat::<i64, 2, 3>::CELLS, 6);
    assert_eq!(SmallMat::<i64, 3, 2>::CELLS, 6);

    let prod = a.matmul(&b);
    // Row 0: [1,2,3] . [10,20,30] = 140; [1,2,3] . [11,21,31] = 146
    // Row 1: [4,5,6] . [10,20,30] = 320; [4,5,6] . [11,21,31] = 335
    assert_eq!(prod.data, [[140, 146], [320, 335]]);
    assert_eq!(prod.transpose().data, [[140, 320], [146, 335]]);

    let t1 = TaggedBuf::<'A', true, 4> {
        elems: [1, 2, 3, 4],
    };
    let t2 = TaggedBuf::<'Ω', false, 2> { elems: [9, 9] };
    assert_eq!(t1.describe(), ('A', true, 4, 10));
    assert_eq!(t2.describe(), ('Ω', false, 2, 0));
}

// ---------------------------------------------------------------------------
// 5. `#[track_caller]` through `dyn Trait`, closures, generics, `catch_unwind`
// ---------------------------------------------------------------------------

trait CallerProbe {
    #[track_caller]
    fn caller_line(&self) -> (u32, &'static str);

    #[track_caller]
    fn maybe_panic(&self, trigger: bool) -> u32;
}

struct ProbeImpl {
    bias: u32,
}

impl CallerProbe for ProbeImpl {
    #[track_caller]
    fn caller_line(&self) -> (u32, &'static str) {
        let loc = Location::caller();
        (loc.line() + self.bias, loc.file())
    }

    #[track_caller]
    fn maybe_panic(&self, trigger: bool) -> u32 {
        if trigger {
            panic!("probe_triggered_at_line_{}", Location::caller().line());
        }
        Location::caller().line() + self.bias
    }
}

#[track_caller]
fn forward_generic<P: CallerProbe + ?Sized>(p: &P) -> (u32, &'static str) {
    p.caller_line()
}

#[track_caller]
fn direct_caller_line() -> u32 {
    Location::caller().line()
}

#[test]
fn ui_track_caller_through_dyn_trait_generics_closures_and_unwind() {
    let concrete = ProbeImpl { bias: 0 };
    let dyn_ref: &dyn CallerProbe = &concrete;
    let boxed: Box<dyn CallerProbe> = Box::new(ProbeImpl { bias: 1000 });

    let expected_direct = line!() + 1;
    let (got_direct, file_direct) = concrete.caller_line();
    assert_eq!(got_direct, expected_direct);
    assert!(file_direct.ends_with("rust2024_and_advanced_safe.rs"));

    let expected_dyn = line!() + 1;
    let (got_dyn, file_dyn) = dyn_ref.caller_line();
    assert_eq!(got_dyn, expected_dyn);
    assert_eq!(file_dyn, file_direct);

    let expected_box = line!() + 1;
    let (got_box, _) = boxed.caller_line();
    assert_eq!(got_box, expected_box + 1000);

    // Transitive `#[track_caller]` forwarding through a `?Sized` generic into `&dyn CallerProbe`.
    let expected_fwd = line!() + 1;
    let (got_fwd, _) = forward_generic(dyn_ref);
    assert_eq!(got_fwd, expected_fwd);

    // Inside a closure: `Location::caller()` reports the call site inside the closure body.
    let call_in_closure = || {
        let inner_expected = line!() + 1;
        let inner_got = direct_caller_line();
        (inner_expected, inner_got)
    };
    let (c_exp, c_got) = call_in_closure();
    assert_eq!(c_exp, c_got);

    // Through `dyn Trait` panic + `catch_unwind`.
    let panic_line = line!() + 2;
    let caught = catch_unwind(AssertUnwindSafe(|| {
        dyn_ref.maybe_panic(true);
    }));
    let payload = caught.expect_err("expected panic through dyn CallerProbe");
    let msg = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .unwrap_or("");
    assert_eq!(msg, format!("probe_triggered_at_line_{panic_line}"));
}

// ---------------------------------------------------------------------------
// 6. `let ... else` drop order, `ControlFlow::try_fold`, deep niche enums
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
struct WrappedNonZero(NonZeroU32);

#[derive(Debug, PartialEq, Eq)]
enum DeepNiche {
    Empty,
    UnitZst(()),
    Wrapped(WrappedNonZero),
    Pair(WrappedNonZero, bool),
}

#[test]
fn ui_let_else_control_flow_and_deep_niche_enums() {
    // `let ... else` diverging via `break` drops earlier locals in exact LIFO order.
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut idx = 0;
    let items = [Some(10), Some(20), None, Some(40)];
    let loop_val = loop {
        let _iter_guard = DropTag::new(&log, "loop_local");
        let Some(v) = items[idx] else {
            log.borrow_mut().push("let_else_break");
            break idx * 100;
        };
        idx += 1;
        if v == 999 {
            break 0;
        }
    };
    assert_eq!(loop_val, 200);
    assert_eq!(
        *log.borrow(),
        vec!["loop_local", "loop_local", "let_else_break", "loop_local",]
    );

    // `Iterator::try_fold` short-circuiting with `ControlFlow` + Drop tracking.
    let log2 = Rc::new(RefCell::new(Vec::new()));
    let guards = [
        (1, DropTag::new(&log2, "g1")),
        (2, DropTag::new(&log2, "g2")),
        (3, DropTag::new(&log2, "g3")),
        (4, DropTag::new(&log2, "g4")),
    ];
    let cf = guards.into_iter().try_fold(0i32, |acc, (n, _g)| {
        if acc + n > 4 {
            ControlFlow::Break(acc)
        } else {
            ControlFlow::Continue(acc + n)
        }
    });
    assert_eq!(cf, ControlFlow::Break(3));
    assert_eq!(*log2.borrow(), vec!["g1", "g2", "g3", "g4"]);

    // Deep `#[repr(transparent)]` NonZero niche enum pattern matching & discriminant round-trip.
    let vals = [
        DeepNiche::Empty,
        DeepNiche::UnitZst(()),
        DeepNiche::Wrapped(WrappedNonZero(NonZeroU32::new(7).unwrap())),
        DeepNiche::Pair(WrappedNonZero(NonZeroU32::new(9).unwrap()), true),
        DeepNiche::Pair(WrappedNonZero(NonZeroU32::new(9).unwrap()), false),
    ];
    let scores: Vec<u32> = vals
        .iter()
        .map(|v| match v {
            DeepNiche::Empty => 0,
            DeepNiche::UnitZst(()) => 1,
            DeepNiche::Wrapped(WrappedNonZero(nz)) => nz.get() * 10,
            DeepNiche::Pair(WrappedNonZero(nz), true) => nz.get() * 100 + 1,
            DeepNiche::Pair(WrappedNonZero(nz), false) => nz.get() * 100,
        })
        .collect();
    assert_eq!(scores, vec![0, 1, 70, 901, 900]);
}

#[derive(Debug, PartialEq, Eq)]
#[repr(transparent)]
struct TransparentResult(Result<i32, ()>);

#[derive(Debug, PartialEq, Eq)]
struct PlainNewtypeResult(Result<i32, ()>);

#[inline(never)]
fn discr_of<T>(x: &T) -> std::mem::Discriminant<T> {
    std::mem::discriminant(x)
}

#[test]
fn ui_discriminant_of_primitives_and_transparent_enum_wrappers() {
    // `core::mem::discriminant` works for primitives, structs, and transparent wrappers over enums.
    assert_eq!(discr_of(&1u32), discr_of(&2u32));
    assert_eq!(discr_of(&"a"), discr_of(&"longer"));

    // A transparent wrapper struct over an enum has only ONE variant (discriminant 0),
    // while equality still inspects the inner enum's variant through promoted `&S(Err(()))`.
    let t_ok = TransparentResult(Ok(1));
    let t_err = TransparentResult(Err(()));
    assert_eq!(discr_of(&t_ok), discr_of(&t_err));
    assert_eq!(TransparentResult(Err(())), TransparentResult(Err(())));
    assert_ne!(TransparentResult(Ok(0)), TransparentResult(Err(())));

    let p_ok = PlainNewtypeResult(Ok(1));
    let p_err = PlainNewtypeResult(Err(()));
    assert_eq!(discr_of(&p_ok), discr_of(&p_err));
    assert_eq!(PlainNewtypeResult(Err(())), PlainNewtypeResult(Err(())));
    assert_ne!(PlainNewtypeResult(Ok(0)), PlainNewtypeResult(Err(())));
}
