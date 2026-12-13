//! Browser timers (`setTimeout`, `setInterval`, `requestAnimationFrame`, `sleep`) and high-resolution time.

use mires::{js_bindings, DisposableCallback, JsFn, JsValue, Promise};

/// Affine handle returned by [`set_timeout`] that cancels the pending timeout when consumed.
///
/// `TimeoutHandle` is non-`Copy` so cancelling a recycled browser timer ID twice is a compile-time
/// error:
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
#[must_use = "store the TimeoutHandle to cancel later or explicitly ignore it"]
#[derive(Debug, PartialEq, Eq)]
pub struct TimeoutHandle(u32);

impl TimeoutHandle {
    /// Returns the raw browser timer identifier.
    #[must_use]
    pub const fn id(&self) -> u32 {
        self.0
    }

    /// Cancels this timeout (`clearTimeout`), consuming the handle so it cannot be cancelled twice.
    pub fn cancel(self) {
        js_clear_timeout(self.0);
    }
}

/// Affine handle returned by [`set_interval`] that stops the repeating timer when consumed.
#[must_use = "store the IntervalHandle to cancel later (or prefer `schedule_interval` for RAII cleanup)"]
#[derive(Debug, PartialEq, Eq)]
pub struct IntervalHandle(u32);

impl IntervalHandle {
    /// Returns the raw browser interval identifier.
    #[must_use]
    pub const fn id(&self) -> u32 {
        self.0
    }

    /// Cancels this repeating interval (`clearInterval`), consuming the handle.
    pub fn cancel(self) {
        js_clear_interval(self.0);
    }
}

/// Affine handle returned by [`request_animation_frame`] that cancels the scheduled frame.
#[must_use = "store the AnimationFrameHandle to cancel later or explicitly ignore it"]
#[derive(Debug, PartialEq, Eq)]
pub struct AnimationFrameHandle(u32);

impl AnimationFrameHandle {
    /// Returns the raw browser animation-frame identifier.
    #[must_use]
    pub const fn id(&self) -> u32 {
        self.0
    }

    /// Cancels this animation frame (`cancelAnimationFrame`), consuming the handle.
    pub fn cancel(self) {
        js_cancel_animation_frame(self.0);
    }
}

/// RAII guard for a repeating browser interval (`setInterval`) backed by a disposable closure.
///
/// Dropping a `ScheduledInterval` automatically invokes `clearInterval` and disposes the captured
/// Rust closure so repeating intervals cannot silently leak. Call [`cancel`](Self::cancel) to stop
/// early, [`forget`](Self::forget) to let it run until page unload, or
/// [`into_handle`](Self::into_handle) to detach into an unmanaged [`IntervalHandle`].
#[must_use = "dropping ScheduledInterval immediately cancels the interval; keep it alive or call `.forget()`"]
pub struct ScheduledInterval {
    active: Option<(u32, DisposableCallback<(), ()>)>,
}

impl ScheduledInterval {
    /// Schedules a repeating callback every `ms` milliseconds whose browser timer and Rust closure
    /// are automatically cleaned up when the returned guard is dropped.
    pub fn new(ms: u32, handler: impl FnMut() + 'static) -> Self {
        let disposable = JsFn::<(), ()>::new_disposable_mut(handler);
        let id = js_set_interval(disposable.as_fn(), ms);
        Self {
            active: Some((id, disposable)),
        }
    }

    /// Returns the raw browser interval identifier.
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
        if let Some((_, disposable)) = self.active.take() {
            let _ = disposable.forget();
        }
    }

    /// Detaches this interval from RAII cleanup and returns an unmanaged [`IntervalHandle`].
    pub fn into_handle(mut self) -> IntervalHandle {
        let Some((id, disposable)) = self.active.take() else {
            return IntervalHandle(0);
        };
        let _ = disposable.forget();
        IntervalHandle(id)
    }
}

impl Drop for ScheduledInterval {
    fn drop(&mut self) {
        if let Some((id, disposable)) = self.active.take() {
            js_clear_interval(id);
            drop(disposable);
        }
    }
}

/// Schedules a one-shot callback after `ms` milliseconds (`setTimeout`).
pub fn set_timeout(ms: u32, handler: impl FnOnce() + 'static) -> TimeoutHandle {
    TimeoutHandle(js_set_timeout(JsFn::new_once(handler), ms))
}

/// Schedules an unmanaged repeating callback every `ms` milliseconds (`setInterval`).
///
/// Prefer [`schedule_interval`] when you want automatic `clearInterval` + closure disposal on drop.
pub fn set_interval(ms: u32, handler: impl FnMut() + 'static) -> IntervalHandle {
    IntervalHandle(js_set_interval(JsFn::new_mut(handler), ms))
}

/// Schedules a repeating callback every `ms` milliseconds managed by an RAII [`ScheduledInterval`]
/// guard that cancels the timer and disposes its closure on drop.
pub fn schedule_interval(ms: u32, handler: impl FnMut() + 'static) -> ScheduledInterval {
    ScheduledInterval::new(ms, handler)
}

/// Schedules a one-shot animation frame callback (`requestAnimationFrame`), receiving the frame
/// timestamp in milliseconds.
pub fn request_animation_frame(handler: impl FnOnce(f64) + 'static) -> AnimationFrameHandle {
    AnimationFrameHandle(js_request_animation_frame(JsFn::new_once(handler)))
}

/// Schedules an animation frame callback accepting a reusable `FnMut(f64)` closure.
pub fn request_animation_frame_mut(handler: impl FnMut(f64) + 'static) -> AnimationFrameHandle {
    AnimationFrameHandle(js_request_animation_frame(JsFn::new_mut(handler)))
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
        queue_microtask, request_animation_frame, schedule_interval, set_interval, set_timeout,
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

            let iv = set_interval(100, || {});
            let _ = iv.id();
            iv.cancel();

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

            let owned3 = String::from("microtask");
            queue_microtask(move || {
                drop(owned3);
            });
        }
        let _keep: fn() = check_all;
    }
}
