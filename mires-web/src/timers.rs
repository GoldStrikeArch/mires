//! Browser timers (`setTimeout`, `setInterval`, `requestAnimationFrame`, `sleep`) and high-resolution time.

use mires::{js_bindings, JsFn, JsValue, Promise};

/// Handle returned by [`set_timeout`] that cancels the pending timeout when invoked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeoutHandle(u32);

impl TimeoutHandle {
    /// Returns the raw browser timer identifier.
    #[must_use]
    pub const fn id(self) -> u32 {
        self.0
    }

    /// Cancels this timeout (`clearTimeout`).
    pub fn cancel(self) {
        js_clear_timeout(self.0);
    }
}

/// Handle returned by [`set_interval`] that stops the repeating timer when invoked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntervalHandle(u32);

impl IntervalHandle {
    /// Returns the raw browser interval identifier.
    #[must_use]
    pub const fn id(self) -> u32 {
        self.0
    }

    /// Cancels this repeating interval (`clearInterval`).
    pub fn cancel(self) {
        js_clear_interval(self.0);
    }
}

/// Handle returned by [`request_animation_frame`] that cancels the scheduled frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnimationFrameHandle(u32);

impl AnimationFrameHandle {
    /// Returns the raw browser animation-frame identifier.
    #[must_use]
    pub const fn id(self) -> u32 {
        self.0
    }

    /// Cancels this animation frame (`cancelAnimationFrame`).
    pub fn cancel(self) {
        js_cancel_animation_frame(self.0);
    }
}

/// Schedules a one-shot callback after `ms` milliseconds (`setTimeout`).
pub fn set_timeout(ms: u32, handler: impl FnOnce() + 'static) -> TimeoutHandle {
    TimeoutHandle(js_set_timeout(JsFn::new_once(handler), ms))
}

/// Schedules a repeating callback every `ms` milliseconds (`setInterval`).
pub fn set_interval(ms: u32, handler: impl FnMut() + 'static) -> IntervalHandle {
    IntervalHandle(js_set_interval(JsFn::new_mut(handler), ms))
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
pub async fn sleep(ms: u32) {
    let promise = js_new_promise(JsFn::new(move |resolve: JsValue| {
        let _ = js_set_timeout_raw(resolve, ms);
    }));
    let _ = promise.await;
}

/// Returns a monotonic high-resolution timestamp in milliseconds (`performance.now()`).
#[must_use]
pub fn performance_now() -> f64 {
    js_performance_now()
}

js_bindings! {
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

    #[js(global, call = "performance.now")]
    fn js_performance_now() -> f64;
}

#[cfg(test)]
#[forbid(unsafe_code)]
mod tests {
    use alloc::string::String;

    use super::{queue_microtask, request_animation_frame, set_timeout};

    #[test]
    fn one_shot_timers_accept_fn_once_under_forbid_unsafe() {
        fn check_all() {
            let owned1 = String::from("timeout");
            let _t = set_timeout(16, move || {
                drop(owned1);
            });
            let owned2 = String::from("raf");
            let _r = request_animation_frame(move |ts: f64| {
                let _ = (owned2, ts);
            });
            let owned3 = String::from("microtask");
            queue_microtask(move || {
                drop(owned3);
            });
        }
        let _keep: fn() = check_all;
    }
}
