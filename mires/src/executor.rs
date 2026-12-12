//! A single-threaded executor for host-driven local futures.

#[cfg(not(mires))]
use alloc::boxed::Box;
use core::future::Future;
#[cfg(mires)]
use core::pin::Pin;
#[cfg(mires)]
use core::task::Poll;
use core::task::{Context, Waker};

use crate::JsValue;

/// Polls one concrete future. The backend passes this function directly to the host driver.
#[cfg(mires)]
fn poll_once<F>(mut future: Pin<&mut F>, waker: Waker) -> bool
where
    F: Future<Output = ()>,
{
    matches!(
        future.as_mut().poll(&mut Context::from_waker(&waker)),
        Poll::Ready(())
    )
}

/// Polls one concrete result future. Its enum value is passed straight to the host driver.
#[cfg(mires)]
fn poll_result<F>(mut future: Pin<&mut F>, waker: Waker) -> Poll<F::Output>
where
    F: Future,
{
    future.as_mut().poll(&mut Context::from_waker(&waker))
}

/// Runs a local future to completion.
///
/// The first poll is synchronous, matching a JavaScript async function and a `Promise` executor.
/// Later wakes are coalesced into microtasks. A host exception from polling stops the task
/// and drops its future before propagating. A drop exception takes precedence. This protects
/// the driver boundary; it does not unwind locals inside the future's poll method.
pub fn spawn_local<F>(future: F)
where
    F: Future<Output = ()> + 'static,
{
    #[cfg(mires)]
    {
        host_spawn(future);
    }
    #[cfg(not(mires))]
    {
        let mut future = Box::pin(future);
        let mut cx = Context::from_waker(Waker::noop());
        let _ = future.as_mut().poll(&mut cx);
    }
}

/// Runs a fallible local future to completion, forwarding any `Err(error)` to `on_err`.
///
/// This is a convenience wrapper around [`spawn_local`] for UI event handlers and RPC tasks that
/// use `?` inside an `async move` block.
pub fn spawn_local_catch<F, E, H>(future: F, on_err: H)
where
    F: Future<Output = Result<(), E>> + 'static,
    H: FnOnce(E) + 'static,
{
    spawn_local(async move {
        if let Err(err) = future.await {
            on_err(err);
        }
    });
}

#[cfg(mires)]
#[expect(
    unsafe_code,
    reason = "host executor marker link_section lowered by rustc_codegen_mires"
)]
#[unsafe(link_section = "rcgjs.host.spawn")]
#[inline(never)]
fn host_spawn<F>(future: F)
where
    F: Future<Output = ()> + 'static,
{
    // Retain `poll_once::<F>` and `drop_in_place::<F>` in rustc's monomorphization graph; calls to
    // this marker are always intercepted by `mires-link` and lowered directly to `__rt.host_spawn`.
    let _ = core::hint::black_box(poll_once::<F> as fn(Pin<&mut F>, Waker) -> bool);
    drop(future);
}

/// Converts one concrete future into a host Promise driven directly by `__rt.host_future_promise`.
#[must_use]
pub(crate) fn promise_from_future<F>(future: F) -> JsValue
where
    F: Future<Output = Result<JsValue, JsValue>> + 'static,
{
    host_promise_future(future)
}

#[cfg(mires)]
#[expect(
    unsafe_code,
    reason = "host executor marker link_section lowered by rustc_codegen_mires"
)]
#[unsafe(link_section = "rcgjs.host.futurepromise")]
#[inline(never)]
fn host_promise_future<F>(future: F) -> JsValue
where
    F: Future<Output = Result<JsValue, JsValue>> + 'static,
{
    // Retain `poll_result::<F>` and `drop_in_place::<F>` in rustc's monomorphization graph; calls
    // to this marker are always intercepted by `mires-link` and lowered directly to
    // `__rt.host_future_promise`.
    let _ = core::hint::black_box(
        poll_result::<F> as fn(Pin<&mut F>, Waker) -> Poll<Result<JsValue, JsValue>>,
    );
    drop(future);
    JsValue::undefined()
}

#[cfg(not(mires))]
fn host_promise_future<F>(future: F) -> JsValue
where
    F: Future<Output = Result<JsValue, JsValue>> + 'static,
{
    let mut future = Box::pin(future);
    let mut cx = Context::from_waker(Waker::noop());
    let _ = future.as_mut().poll(&mut cx);
    JsValue::undefined()
}
