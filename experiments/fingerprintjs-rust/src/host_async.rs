//! Small Promise and timer helpers shared by asynchronous entropy sources.

use mires::{callback_once, invoke, js_bindings, JsFn, JsObject, JsValue, Promise};

use crate::{get, get_key, global_this, set_timeout, window};

js_bindings! {
    #[js(new = "Promise")]
    fn new_promise(executor: JsFn<(JsValue, JsValue)>) -> Promise;
}

pub(crate) fn promise(executor: impl FnOnce(JsValue, JsValue) + 'static) -> Promise {
    new_promise(JsFn::new_once(executor))
}

/// Settles a native Promise resolver or rejecter.
pub fn settle(function: JsValue, value: JsValue) {
    let _ = invoke(function, JsValue::undefined(), &[value]);
}

/// Returns a Promise settled by `setTimeout`.
#[must_use]
pub fn wait(milliseconds: f64) -> Promise {
    promise(move |resolve, _| {
        let callback = callback_once(move || settle(resolve, JsValue::undefined()));
        let _timer = set_timeout(callback, milliseconds);
    })
}

fn idle_timeouts(delay_fallback: Option<f64>) -> (f64, f64) {
    let delay = delay_fallback.unwrap_or(50.0);
    (delay, delay * 2.0)
}

#[must_use]
pub fn prepare_for_sources(delay_fallback: Option<f64>) -> Promise {
    let (fallback, deadline) = idle_timeouts(delay_fallback);
    let host_window = window();
    let request_idle = get(host_window, "requestIdleCallback");
    if !request_idle.is_truthy() {
        return wait(fallback.min(deadline));
    }

    promise(move |resolve, _| {
        let callback =
            callback_once(move |_deadline: JsValue| settle(resolve, JsValue::undefined()));
        let options = JsObject::new().with_prop("timeout", deadline.into());
        let _handle = invoke(request_idle, host_window, &[callback, options.as_value()]);
    })
}

/// Applies JavaScript's `instanceof` protocol without handwritten JavaScript.
#[must_use]
pub fn instance_of(value: JsValue, constructor: JsValue) -> bool {
    let symbol = get(global_this(), "Symbol");
    let has_instance = get(symbol, "hasInstance");
    let predicate = get_key(constructor, has_instance);
    invoke(predicate, constructor, &[value]).read()
}

#[cfg(test)]
mod tests {
    #[test]
    fn prepare_uses_the_upstream_default_and_deadline_ratio() {
        assert_eq!(super::idle_timeouts(None), (50.0, 100.0));
        assert_eq!(super::idle_timeouts(Some(0.0)), (0.0, 0.0));
        assert_eq!(super::idle_timeouts(Some(2.75)), (2.75, 5.5));
    }
}
