//! Browser timers (`setTimeout`, `setInterval`, `requestAnimationFrame`, `sleep`) and
//! high-resolution time.
//!
//! All timer handles ([`TimeoutHandle`], [`IntervalHandle`], [`AnimationFrameHandle`], and
//! [`ScheduledInterval`]) follow consistent RAII cleanup semantics: dropping a handle cancels the
//! underlying browser timer (and disposes any repeating Rust closure). Call `.forget()` when you
//! intentionally want a timer to keep running after dropping its handle.

use core::fmt;
use mires::{js_bindings, DisposableCallback, JsFn, JsValue, Promise};

/// RAII handle returned by [`set_timeout`] that cancels the pending timeout on drop or
/// [`cancel`](Self::cancel).
///
/// `TimeoutHandle` is non-`Copy` so cancelling a timer ID twice is a compile-time error:
///
/// ```compile_fail
/// use mires_web::set_timeout;
///
/// fn cannot_double_cancel() {
///     let handle = set_timeout(16, || {});
///     handle.cancel();
///     handle.cancel();
/// }
/// ```
#[must_use = "dropping TimeoutHandle immediately cancels the timeout; keep it alive or call `.forget()`"]
#[derive(Debug, PartialEq, Eq)]
pub struct TimeoutHandle {
    active: Option<u32>,
}

impl TimeoutHandle {
    /// Returns the raw browser timer identifier, or `0` if already detached.
    #[must_use]
    pub const fn id(&self) -> u32 {
        match self.active {
            Some(id) => id,
            None => 0,
        }
    }

    /// Cancels this timeout (`clearTimeout`), consuming the handle so it cannot be cancelled twice.
    pub fn cancel(mut self) {
        if let Some(id) = self.active.take() {
            js_clear_timeout(id);
        }
    }

    /// Detaches this handle from RAII cleanup so the timeout fires normally even after drop.
    pub fn forget(mut self) {
        self.active = None;
    }
}

impl Drop for TimeoutHandle {
    fn drop(&mut self) {
        if let Some(id) = self.active.take() {
            js_clear_timeout(id);
        }
    }
}

/// RAII handle returned by [`set_interval`] backed by a disposable closure.
///
/// Dropping an `IntervalHandle` automatically invokes `clearInterval` and disposes its captured
/// Rust closure so repeating intervals cannot leak. Call [`cancel`](Self::cancel) to stop early or
/// [`forget`](Self::forget) to let it run until page unload.
///
/// ```compile_fail
/// use mires_web::set_interval;
///
/// fn cannot_double_cancel() {
///     let handle = set_interval(100, || {});
///     handle.cancel();
///     handle.cancel();
/// }
/// ```
#[must_use = "dropping IntervalHandle immediately cancels the interval; keep it alive or call `.forget()`"]
pub struct IntervalHandle {
    active: Option<(u32, Option<DisposableCallback<(), ()>>)>,
}

impl fmt::Debug for IntervalHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IntervalHandle")
            .field("id", &self.id())
            .finish()
    }
}

impl IntervalHandle {
    /// Returns the raw browser interval identifier, or `0` if already detached.
    #[must_use]
    pub fn id(&self) -> u32 {
        self.active.as_ref().map_or(0, |(id, _)| *id)
    }

    /// Cancels this repeating interval (`clearInterval`) and disposes its Rust closure immediately.
    pub fn cancel(mut self) {
        if let Some((id, disposable)) = self.active.take() {
            js_clear_interval(id);
            drop(disposable);
        }
    }

    /// Detaches this interval from RAII cleanup so it keeps running until page unload.
    pub fn forget(mut self) {
        if let Some((_, Some(disposable))) = self.active.take() {
            let _ = disposable.forget();
        }
    }
}

impl Drop for IntervalHandle {
    fn drop(&mut self) {
        if let Some((id, disposable)) = self.active.take() {
            js_clear_interval(id);
            drop(disposable);
        }
    }
}

/// RAII handle returned by [`request_animation_frame`] and [`request_animation_frame_mut`] that
/// cancels the scheduled frame on drop or [`cancel`](Self::cancel).
///
/// ```compile_fail
/// use mires_web::request_animation_frame;
///
/// fn cannot_double_cancel() {
///     let handle = request_animation_frame(|_| {});
///     handle.cancel();
///     handle.cancel();
/// }
/// ```
#[must_use = "dropping AnimationFrameHandle immediately cancels the frame; keep it alive or call `.forget()`"]
pub struct AnimationFrameHandle {
    active: Option<u32>,
    disposable: Option<DisposableCallback<(f64,), ()>>,
}

impl fmt::Debug for AnimationFrameHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnimationFrameHandle")
            .field("id", &self.id())
            .finish()
    }
}

impl AnimationFrameHandle {
    /// Returns the raw browser animation-frame identifier, or `0` if already detached.
    #[must_use]
    pub const fn id(&self) -> u32 {
        match self.active {
            Some(id) => id,
            None => 0,
        }
    }

    /// Cancels this animation frame (`cancelAnimationFrame`) and disposes its closure if managed.
    pub fn cancel(mut self) {
        if let Some(id) = self.active.take() {
            js_cancel_animation_frame(id);
        }
        drop(self.disposable.take());
    }

    /// Detaches this handle from RAII cleanup so the scheduled animation frame fires after drop.
    pub fn forget(mut self) {
        self.active = None;
        if let Some(disposable) = self.disposable.take() {
            let _ = disposable.forget();
        }
    }
}

impl Drop for AnimationFrameHandle {
    fn drop(&mut self) {
        if let Some(id) = self.active.take() {
            js_cancel_animation_frame(id);
        }
        drop(self.disposable.take());
    }
}

/// RAII guard for a repeating browser interval (`setInterval`) backed by a disposable closure.
///
/// Equivalent to [`IntervalHandle`]; kept for backwards compatibility with existing callers.
#[must_use = "dropping ScheduledInterval immediately cancels the interval; keep it alive or call `.forget()`"]
#[derive(Debug)]
pub struct ScheduledInterval {
    inner: IntervalHandle,
}

impl ScheduledInterval {
    /// Schedules a repeating callback every `ms` milliseconds whose browser timer and Rust closure
    /// are automatically cleaned up when the returned guard is dropped.
    pub fn new(ms: u32, handler: impl FnMut() + 'static) -> Self {
        Self {
            inner: set_interval(ms, handler),
        }
    }

    /// Returns the raw browser interval identifier.
    #[must_use]
    pub fn id(&self) -> u32 {
        self.inner.id()
    }

    /// Cancels this repeating interval (`clearInterval`) and disposes its Rust closure immediately.
    pub fn cancel(self) {
        self.inner.cancel();
    }

    /// Detaches this interval from RAII cleanup so it keeps running until page unload.
    pub fn forget(self) {
        self.inner.forget();
    }

    /// Unwraps this guard into its underlying RAII [`IntervalHandle`] without leaking the closure.
    pub fn into_handle(self) -> IntervalHandle {
        self.inner
    }
}

/// Schedules a one-shot callback after `ms` milliseconds (`setTimeout`).
///
/// Dropping the returned [`TimeoutHandle`] cancels the timeout unless `.forget()` is called.
pub fn set_timeout(ms: u32, handler: impl FnOnce() + 'static) -> TimeoutHandle {
    TimeoutHandle {
        active: Some(js_set_timeout(JsFn::new_once(handler), ms)),
    }
}

fn set_interval_inner<F: FnMut() + 'static>(ms: u32, handler: F) -> IntervalHandle {
    if core::mem::needs_drop::<F>() {
        let disposable = JsFn::<(), ()>::new_disposable_mut(handler);
        let id = js_set_interval(disposable.as_fn(), ms);
        IntervalHandle {
            active: Some((id, Some(disposable))),
        }
    } else {
        let cb = JsFn::<(), ()>::new_mut(handler);
        let id = js_set_interval(cb, ms);
        IntervalHandle {
            active: Some((id, None)),
        }
    }
}

/// Schedules a repeating callback every `ms` milliseconds (`setInterval`) backed by a disposable
/// closure.
///
/// Dropping the returned [`IntervalHandle`] automatically calls `clearInterval` and disposes the
/// captured Rust closure unless `.forget()` is called.
pub fn set_interval(ms: u32, handler: impl FnMut() + 'static) -> IntervalHandle {
    set_interval_inner(ms, handler)
}

/// Schedules a repeating callback every `ms` milliseconds managed by an RAII [`ScheduledInterval`]
/// guard that cancels the timer and disposes its closure on drop.
pub fn schedule_interval(ms: u32, handler: impl FnMut() + 'static) -> ScheduledInterval {
    ScheduledInterval::new(ms, handler)
}

/// Schedules a one-shot animation frame callback (`requestAnimationFrame`), receiving the frame
/// timestamp in milliseconds.
///
/// Dropping the returned [`AnimationFrameHandle`] cancels the frame unless `.forget()` is called.
pub fn request_animation_frame(handler: impl FnOnce(f64) + 'static) -> AnimationFrameHandle {
    AnimationFrameHandle {
        active: Some(js_request_animation_frame(JsFn::new_once(handler))),
        disposable: None,
    }
}

fn request_animation_frame_mut_inner<F: FnMut(f64) + 'static>(handler: F) -> AnimationFrameHandle {
    if core::mem::needs_drop::<F>() {
        let disposable = JsFn::<(f64,), ()>::new_disposable_mut(handler);
        let id = js_request_animation_frame(disposable.as_fn());
        AnimationFrameHandle {
            active: Some(id),
            disposable: Some(disposable),
        }
    } else {
        let cb = JsFn::<(f64,), ()>::new_mut(handler);
        let id = js_request_animation_frame(cb);
        AnimationFrameHandle {
            active: Some(id),
            disposable: None,
        }
    }
}

/// Schedules an animation frame callback accepting a reusable `FnMut(f64)` closure backed by a
/// disposable callback.
pub fn request_animation_frame_mut(handler: impl FnMut(f64) + 'static) -> AnimationFrameHandle {
    request_animation_frame_mut_inner(handler)
}

/// Queues a one-shot microtask (`queueMicrotask`).
pub fn queue_microtask(handler: impl FnOnce() + 'static) {
    js_queue_microtask(JsFn::new_once(handler));
}

/// Asynchronously sleeps for `ms` milliseconds using a host `Promise` + `setTimeout`.
///
/// Dropping the returned future before it completes automatically cancels the pending timeout
/// via `clearTimeout`, and the executor closure is scoped with zero permanent capture leaks.
pub async fn sleep(ms: u32) {
    struct CancelTimeout(Option<u32>);
    impl Drop for CancelTimeout {
        fn drop(&mut self) {
            if let Some(id) = self.0.take() {
                js_clear_timeout(id);
            }
        }
    }

    let mut guard = CancelTimeout(None);
    let promise = JsFn::with_scoped_mut(
        |resolve: JsValue| {
            guard.0 = Some(js_set_timeout_raw(resolve, ms));
        },
        js_new_promise,
    );
    let _ = promise.await;
    guard.0 = None;
}

js_bindings! {
    /// Returns a monotonic high-resolution timestamp in milliseconds (`performance.now()`).
    #[must_use]
    #[js(global, call = "performance.now")]
    pub fn performance_now() -> f64;

    #[js(global, call = "setTimeout")]
    fn js_set_timeout(cb: JsFn<(), ()>, ms: u32) -> u32;

    #[js(global, call = "setTimeout")]
    fn js_set_timeout_raw(cb: JsValue, ms: u32) -> u32;

    #[js(global, call = "clearTimeout")]
    fn js_clear_timeout(id: u32);

    #[js(global, call = "setInterval")]
    fn js_set_interval(cb: JsFn<(), ()>, ms: u32) -> u32;

    #[js(global, call = "clearInterval")]
    fn js_clear_interval(id: u32);

    #[js(global, call = "requestAnimationFrame")]
    fn js_request_animation_frame(cb: JsFn<(f64,), ()>) -> u32;

    #[js(global, call = "cancelAnimationFrame")]
    fn js_cancel_animation_frame(id: u32);

    #[js(global, call = "queueMicrotask")]
    fn js_queue_microtask(cb: JsFn<(), ()>);

    #[js(new = "Promise")]
    fn js_new_promise(executor: JsFn<(JsValue,), ()>) -> Promise;
}

#[cfg(test)]
#[forbid(unsafe_code)]
mod tests {
    use alloc::string::String;

    use super::{
        queue_microtask, request_animation_frame, request_animation_frame_mut, schedule_interval,
        set_interval, set_timeout,
    };

    #[test]
    fn one_shot_timers_and_scheduled_interval_compile_under_forbid_unsafe() {
        fn check_all() {
            let owned1 = String::from("timeout");
            let t = set_timeout(16, move || {
                drop(owned1);
            });
            let _ = t.id();
            t.cancel();

            let t_forget = set_timeout(16, || {});
            t_forget.forget();

            let iv = set_interval(100, || {});
            let _ = iv.id();
            iv.cancel();

            let iv_forget = set_interval(100, || {});
            iv_forget.forget();

            let guard = schedule_interval(250, || {});
            let _ = guard.id();
            guard.cancel();

            let guard_forget = schedule_interval(250, || {});
            guard_forget.forget();

            let guard_detach = schedule_interval(250, || {});
            guard_detach.into_handle().cancel();

            let owned2 = String::from("raf");
            let r = request_animation_frame(move |ts: f64| {
                let _ = (owned2, ts);
            });
            let _ = r.id();
            r.cancel();

            let r_forget = request_animation_frame(|_| {});
            r_forget.forget();

            let r_mut = request_animation_frame_mut(|_| {});
            r_mut.cancel();

            let owned3 = String::from("microtask");
            queue_microtask(move || {
                drop(owned3);
            });
        }
        let _keep: fn() = check_all;
    }
}
