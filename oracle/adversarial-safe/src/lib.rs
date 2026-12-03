#![forbid(unsafe_code)]

//! Shared safe-Rust helpers for the Mires Adversarial Safe-Rust Stress Suite.

use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

/// Shared ordered log of drop events recorded by RAII guards.
#[derive(Clone, Default, Debug)]
pub struct DropLog {
    events: Rc<RefCell<Vec<String>>>,
}

impl DropLog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&self, label: impl Into<String>) {
        self.events.borrow_mut().push(label.into());
    }

    pub fn snapshot(&self) -> Vec<String> {
        self.events.borrow().clone()
    }

    pub fn len(&self) -> usize {
        self.events.borrow().len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.borrow().is_empty()
    }

    pub fn clear(&self) {
        self.events.borrow_mut().clear();
    }
}

/// RAII guard that logs its label and whether `std::thread::panicking()` was true on drop.
pub struct DropGuard {
    log: DropLog,
    label: String,
    record_panicking: bool,
    payload: Vec<u8>,
}

impl DropGuard {
    pub fn new(log: &DropLog, label: impl Into<String>) -> Self {
        Self {
            log: log.clone(),
            label: label.into(),
            record_panicking: false,
            payload: vec![1, 2, 3, 4],
        }
    }

    pub fn with_panicking_tag(log: &DropLog, label: impl Into<String>) -> Self {
        Self {
            log: log.clone(),
            label: label.into(),
            record_panicking: true,
            payload: vec![5, 6, 7, 8],
        }
    }

    pub fn payload_sum(&self) -> u32 {
        self.payload.iter().map(|&b| u32::from(b)).sum()
    }
}

impl Drop for DropGuard {
    fn drop(&mut self) {
        let sum = self.payload_sum();
        debug_assert!(sum > 0);
        if self.record_panicking {
            let state = if std::thread::panicking() {
                "unwind"
            } else {
                "normal"
            };
            self.log.push(format!("{}:{state}", self.label));
        } else {
            self.log.push(self.label.clone());
        }
    }
}

/// Minimal safe no-op `Wake` implementation for single-threaded manual `Future` polling.
struct NoopWake;

impl Wake for NoopWake {
    fn wake(self: Arc<Self>) {}
    fn wake_by_ref(self: &Arc<Self>) {}
}

/// Constructs a safe no-op `Waker`.
pub fn noop_waker() -> Waker {
    Waker::from(Arc::new(NoopWake))
}

/// Future that yields `Poll::Pending` exactly `remaining` times before returning `Poll::Ready(value)`.
pub struct YieldN<T> {
    remaining: usize,
    value: Option<T>,
}

impl<T> Unpin for YieldN<T> {}

impl<T> YieldN<T> {
    pub fn new(yields: usize, value: T) -> Self {
        Self {
            remaining: yields,
            value: Some(value),
        }
    }
}

impl<T> Future for YieldN<T> {
    type Output = T;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if self.remaining > 0 {
            self.remaining -= 1;
            cx.waker().wake_by_ref();
            Poll::Pending
        } else {
            Poll::Ready(self.value.take().expect("YieldN polled after completion"))
        }
    }
}

/// Polls a future synchronously until completion, returning `(output, poll_count)`.
pub fn drive_to_completion<F: Future>(fut: F) -> (F::Output, usize) {
    let waker = noop_waker();
    let mut cx = Context::from_waker(&waker);
    let mut fut = Box::pin(fut);
    let mut polls = 0usize;
    loop {
        polls += 1;
        assert!(
            polls <= 10_000,
            "future did not complete within 10,000 polls"
        );
        if let Poll::Ready(out) = fut.as_mut().poll(&mut cx) {
            return (out, polls);
        }
    }
}

/// Signed-magnitude ULP distance between two finite `f64` values.
pub fn f64_ulp_distance(a: f64, b: f64) -> u64 {
    assert!(
        a.is_finite() && b.is_finite(),
        "expected finite f64s, got {a} vs {b}"
    );
    fn ordered(x: f64) -> u64 {
        let bits = x.to_bits();
        if (bits >> 63) != 0 {
            !bits
        } else {
            bits ^ (1u64 << 63)
        }
    }
    ordered(a).abs_diff(ordered(b))
}

/// Signed-magnitude ULP distance between two finite `f32` values.
pub fn f32_ulp_distance(a: f32, b: f32) -> u32 {
    assert!(
        a.is_finite() && b.is_finite(),
        "expected finite f32s, got {a} vs {b}"
    );
    fn ordered(x: f32) -> u32 {
        let bits = x.to_bits();
        if (bits >> 31) != 0 {
            !bits
        } else {
            bits ^ (1u32 << 31)
        }
    }
    ordered(a).abs_diff(ordered(b))
}

/// Deterministic LCG for reproducible stress workloads (no external RNG crate needed).
#[derive(Clone, Debug)]
pub struct DeterministicRng(u64);

impl DeterministicRng {
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    pub fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}
