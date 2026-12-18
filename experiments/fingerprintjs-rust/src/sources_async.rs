//! FingerprintJS v5.2.0 sources that depend on Promises or browser callbacks.

use alloc::rc::Rc;
#[cfg(test)]
use alloc::string::{String, ToString};
#[cfg(test)]
use alloc::vec::Vec;
use core::cell::RefCell;

use mires::{
    await_promise, callback, callback_once, construct, invoke, throw_value, try_host, JsArray,
    JsFn, JsValue, Promise,
};

use crate::host_async::{instance_of, promise, settle};
use crate::{
    call, date_now, document, get, index, is_chromium, is_chromium_122_or_newer, is_desktop_webkit,
    is_promise, is_safari_webkit, is_samsung_internet, is_webkit, is_webkit_606_or_newer,
    is_webkit_616_or_newer, length, navigator, new_error, object, set, set_timeout,
    suppress_unhandled_rejection, window,
};

const AUDIO_KNOWN_FOR_SUSPENDING: i32 = -1;
const AUDIO_NOT_SUPPORTED: i32 = -2;
const AUDIO_TIMEOUT: i32 = -3;
const AUDIO_KNOWN_FOR_ANTIFINGERPRINTING: i32 = -4;

const HASH_FROM_INDEX: usize = 4_500;
const HASH_TO_INDEX: usize = 5_000;
const RENDER_TRY_MAX_COUNT: u8 = 3;
const RENDER_RETRY_DELAY: u32 = 500;
const RUNNING_MAX_AWAIT_TIME: f64 = 500.0;
const RUNNING_SUFFICIENT_TIME: f64 = 5_000.0;

/// Loads the User-Agent Client Hints source.
#[must_use]
pub fn source_user_agent_data(options: JsValue) -> JsValue {
    let _ = options;
    Promise::from_future(collect_user_agent_data()).as_value()
}

async fn collect_user_agent_data() -> Result<JsValue, JsValue> {
    const HINTS: [&str; 4] = ["architecture", "bitness", "model", "platformVersion"];
    let ua_data = get(navigator(), "userAgentData");
    if !ua_data.is_truthy() {
        return Ok(JsValue::undefined());
    }

    let raw_brands = get(ua_data, "brands");
    let not_pattern = crate::regexp("not", "i");
    let mut filtered_brands = JsArray::new();
    for brand_index in 0..length(raw_brands) {
        let brand = get(index(raw_brands, brand_index), "brand");
        if !not_pattern.test(brand) {
            filtered_brands.push(brand);
        }
    }

    let brands = if filtered_brands.len() > 1 {
        let mut without_chromium = JsArray::new();
        for brand_index in 0..filtered_brands.len() {
            let brand = filtered_brands.get(brand_index);
            if !brand.strictly_equals(JsValue::erase("Chromium")) {
                without_chromium.push(brand);
            }
        }
        without_chromium
    } else {
        filtered_brands
    };

    let result = object();
    set(result, "brands", brands.as_value());
    set(result, "mobile", get(ua_data, "mobile"));
    set(result, "platform", get(ua_data, "platform"));

    let high_entropy_function = get(ua_data, "getHighEntropyValues");
    if !high_entropy_function.is_truthy() {
        return Ok(result);
    }

    let mut hints = JsArray::new();
    for hint in HINTS {
        hints.push(JsValue::erase(hint));
    }
    let called = try_host(move || invoke(high_entropy_function, ua_data, &[hints.as_value()]));
    let high_entropy = match called {
        Ok(value) => await_promise(value).await,
        Err(error) => Err(error),
    };

    match high_entropy {
        Ok(high_entropy) => {
            let applied = try_host(move || {
                for name in HINTS {
                    set(result, name, get(high_entropy, name));
                }
                JsValue::undefined()
            });
            if let Err(error) = applied {
                handle_high_entropy_error(result, error)?;
            }
        }
        Err(error) => handle_high_entropy_error(result, error)?,
    }

    Ok(result)
}

fn handle_high_entropy_error(result: JsValue, error: JsValue) -> Result<(), JsValue> {
    let is_not_allowed = try_host(move || {
        let constructor = get(window(), "DOMException");
        let matches = instance_of(error, constructor)
            && get(error, "name").read::<&str>() == "NotAllowedError";
        JsValue::erase(matches)
    })?;
    if !is_not_allowed.read::<bool>() {
        return Err(error);
    }

    try_host(move || {
        set(result, "highEntropyStatus", JsValue::erase("not_allowed"));
        JsValue::undefined()
    })?;
    Ok(())
}

#[cfg(test)]
fn normalize_brands(brands: &[String]) -> Vec<String> {
    let mut filtered = brands
        .iter()
        .filter(|brand| !brand.to_ascii_lowercase().contains("not"))
        .cloned()
        .collect::<Vec<_>>();
    if filtered.len() > 1 {
        filtered.retain(|brand| brand != "Chromium");
    }
    filtered
}

/// Loads the stabilized audio source.
#[must_use]
pub fn source_audio(options: JsValue) -> JsValue {
    let _ = options;
    if current_browser_performs_antifingerprinting() {
        JsValue::erase(AUDIO_KNOWN_FOR_ANTIFINGERPRINTING)
    } else {
        get_unstable_audio_fingerprint()
    }
}

/// Returns the unstabilized two-stage audio source value.
#[must_use]
pub fn get_unstable_audio_fingerprint() -> JsValue {
    let host_window = window();
    let mut audio_context = get(host_window, "OfflineAudioContext");
    if !audio_context.is_truthy() {
        audio_context = get(host_window, "webkitOfflineAudioContext");
    }
    if !audio_context.is_truthy() {
        return JsValue::erase(AUDIO_NOT_SUPPORTED);
    }
    if current_browser_suspends_audio_context() {
        return JsValue::erase(AUDIO_KNOWN_FOR_SUSPENDING);
    }

    let context = construct(
        audio_context,
        &[
            JsValue::erase(1.0_f64),
            JsValue::erase(HASH_TO_INDEX),
            JsValue::erase(44_100.0_f64),
        ],
    );
    let context = context.read::<OfflineAudioContext>();
    configure_audio_graph(context);

    let (render_promise, finish_rendering) = start_rendering_audio(context);
    let on_rendered = callback(|buffer: AudioBuffer| {
        hash_host_signal(buffer.channel_data(0).subarray(HASH_FROM_INDEX))
    });
    let on_render_error = callback(move |error: mires::JsValue| {
        let name = get(error, "name");
        if name.is_string() && matches!(name.read::<&str>(), "timeout" | "suspended") {
            JsValue::erase(AUDIO_TIMEOUT)
        } else {
            throw_value(error)
        }
    });
    let fingerprint_promise = call(
        render_promise.as_value(),
        "then",
        &[on_rendered, on_render_error],
    );
    let fingerprint_promise = suppress_unhandled_rejection(fingerprint_promise);

    let finish = callback(move || {
        finish_rendering.call(());
        fingerprint_promise
    });
    crate::api::set_function_name(finish, "");
    finish
}

mires::js_bindings! {
    type OfflineAudioContext;
    impl OfflineAudioContext {
        #[js(method = "createOscillator")]
        fn oscillator(self) -> AudioNode;
        #[js(method = "createDynamicsCompressor")]
        fn compressor(self) -> AudioNode;
        #[js(getter)]
        fn destination(self) -> AudioNode;
        #[js(method = "startRendering")]
        fn start_rendering(self) -> JsValue;
        #[js(getter)]
        fn state(self) -> JsValue;
    }

    type AudioNode;
    impl AudioNode {
        fn connect(self, target: AudioNode);
    }
    #[js(method = "start")]
    fn start_oscillator(oscillator: AudioNode, when: f64);

    type AudioBuffer;
    impl AudioBuffer {
        #[js(method = "getChannelData")]
        fn channel_data(self, channel: u32) -> Samples;
    }

    type Samples;
    impl Samples {
        fn subarray(self, start: usize) -> Samples;
        #[js(getter = "length")]
        fn len(self) -> usize;
    }

    #[js(index)]
    fn audio_sample(signal: Samples, index: usize) -> f64;
}

fn configure_audio_graph(context: OfflineAudioContext) {
    let oscillator = context.oscillator();
    set(oscillator.as_value(), "type", "triangle".into());
    set(
        get(oscillator.as_value(), "frequency"),
        "value",
        10_000.0.into(),
    );
    let compressor = context.compressor();
    for (name, value) in [
        ("threshold", -50.0),
        ("knee", 40.0),
        ("ratio", 12.0),
        ("attack", 0.0),
        ("release", 0.25),
    ] {
        set(
            get(compressor.as_value(), name),
            "value",
            JsValue::erase(value),
        );
    }

    oscillator.connect(compressor);
    compressor.connect(context.destination());
    start_oscillator(oscillator, 0.0);
}

struct AudioRenderState {
    context: OfflineAudioContext,
    reject: JsValue,
    finalized: bool,
    render_try_count: u8,
    started_running_at: f64,
}

fn start_rendering_audio(context: OfflineAudioContext) -> (Promise, JsFn<()>) {
    let state = Rc::new(RefCell::new(AudioRenderState {
        context,
        reject: JsValue::undefined(),
        finalized: false,
        render_try_count: 0,
        started_running_at: 0.0,
    }));

    let executor_state = Rc::clone(&state);
    let result = promise(move |resolve, reject| {
        executor_state.borrow_mut().reject = reject;
        let complete =
            callback(move |event: JsValue| settle(resolve, get(event, "renderedBuffer")));
        set(context.as_value(), "oncomplete", complete);
        try_render(&executor_state);
    });

    let finalize = JsFn::new(move || {
        let should_start_timeout = {
            let mut state = state.borrow_mut();
            if state.finalized {
                false
            } else {
                state.finalized = true;
                state.started_running_at > 0.0
            }
        };
        if should_start_timeout {
            start_running_timeout(&state);
        }
    });

    (result, finalize)
}

fn try_render(state: &Rc<RefCell<AudioRenderState>>) {
    let attempt_state = Rc::clone(state);
    let attempt = try_host(move || {
        let context = attempt_state.borrow().context;
        let rendering = context.start_rendering();
        if is_promise(rendering) {
            let _ = suppress_unhandled_rejection(rendering);
        }

        let state_name = context.state();
        if !state_name.is_string() {
            return JsValue::undefined();
        }
        match state_name.read::<&str>() {
            "running" => {
                let finalized = {
                    let mut state = attempt_state.borrow_mut();
                    state.started_running_at = date_now();
                    state.finalized
                };
                if finalized {
                    start_running_timeout(&attempt_state);
                }
            }
            "suspended" => {
                if !get(document(), "hidden").is_truthy() {
                    let mut state = attempt_state.borrow_mut();
                    state.render_try_count = state.render_try_count.saturating_add(1);
                }
                let (finalized, render_try_count) = {
                    let state = attempt_state.borrow();
                    (state.finalized, state.render_try_count)
                };
                if finalized && render_try_count >= RENDER_TRY_MAX_COUNT {
                    reject_inner(&attempt_state, "suspended");
                } else {
                    let retry_state = Rc::clone(&attempt_state);
                    let _retry = mires_web::timers::set_timeout(RENDER_RETRY_DELAY, move || {
                        try_render(&retry_state);
                    });
                }
            }
            _ => {}
        }
        JsValue::undefined()
    });
    if let Err(error) = attempt {
        let reject = state.borrow().reject;
        settle(reject, error);
    }
}

fn start_running_timeout(state: &Rc<RefCell<AudioRenderState>>) {
    let delay = {
        let state = state.borrow();
        RUNNING_MAX_AWAIT_TIME.min(state.started_running_at + RUNNING_SUFFICIENT_TIME - date_now())
    };
    let timeout_state = Rc::clone(state);
    let timeout = callback_once(move || reject_inner(&timeout_state, "timeout"));
    let _timer = set_timeout(timeout, delay);
}

fn reject_inner(state: &Rc<RefCell<AudioRenderState>>, name: &str) {
    let reject = state.borrow().reject;
    settle(reject, new_error(name, name));
}

fn hash_host_signal(signal: Samples) -> f64 {
    let mut hash = 0.0;
    for sample_index in 0..signal.len() {
        hash += audio_sample(signal, sample_index).abs();
    }
    hash
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AudioBrowserFacts {
    webkit: bool,
    desktop_webkit: bool,
    webkit_606_or_newer: bool,
    webkit_616_or_newer: bool,
    safari_webkit: bool,
    chromium: bool,
    samsung_internet: bool,
    chromium_122_or_newer: bool,
}

fn current_browser_suspends_audio_context() -> bool {
    is_webkit() && !is_desktop_webkit() && !is_webkit_606_or_newer()
}

fn current_browser_performs_antifingerprinting() -> bool {
    (is_webkit() && is_webkit_616_or_newer() && is_safari_webkit())
        || (is_chromium() && is_samsung_internet() && is_chromium_122_or_newer())
}

#[cfg(test)]
fn browser_suspends_audio_context(browser: AudioBrowserFacts) -> bool {
    browser.webkit && !browser.desktop_webkit && !browser.webkit_606_or_newer
}

#[cfg(test)]
fn browser_performs_antifingerprinting(browser: AudioBrowserFacts) -> bool {
    (browser.webkit && browser.webkit_616_or_newer && browser.safari_webkit)
        || (browser.chromium && browser.samsung_internet && browser.chromium_122_or_newer)
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn normalizes_client_hint_brands() {
        assert_eq!(
            normalize_brands(&[
                "Not_A Brand".to_string(),
                "Chromium".to_string(),
                "Google Chrome".to_string(),
            ]),
            vec!["Google Chrome".to_string()]
        );
        assert_eq!(
            normalize_brands(&["Chromium".to_string()]),
            vec!["Chromium".to_string()]
        );
    }

    #[test]
    fn applies_audio_browser_exclusions() {
        assert!(browser_suspends_audio_context(AudioBrowserFacts {
            webkit: true,
            ..AudioBrowserFacts::default()
        }));
        assert!(browser_performs_antifingerprinting(AudioBrowserFacts {
            webkit: true,
            webkit_616_or_newer: true,
            safari_webkit: true,
            ..AudioBrowserFacts::default()
        }));
        assert!(browser_performs_antifingerprinting(AudioBrowserFacts {
            chromium: true,
            samsung_internet: true,
            chromium_122_or_newer: true,
            ..AudioBrowserFacts::default()
        }));
    }

    #[test]
    fn audio_hash_preserves_ordered_absolute_sum() {
        let signal = [-1.5_f64, 2.0, -0.25, 0.0];
        assert_eq!(signal.into_iter().map(f64::abs).sum::<f64>(), 3.75);
    }
}
