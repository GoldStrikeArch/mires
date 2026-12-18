//! Dynamic entropy-source lifecycle compatible with FingerprintJS v5.2.0.

use mires::{callback, invoke, try_host, JsArray, JsFn, JsObject, JsValue, Promise, TypedPromise};

use crate::{
    call, collection_break, date_now, get_key, index, is_promise, length, object, object_keys,
    promise_all, set, set_key, suppress_unhandled_rejection, LOOP_RELEASE_INTERVAL,
    SOURCE_FUNCTION_NAMES, SOURCE_NAMES,
};

/// Starts one source immediately and returns its reusable component getter.
#[must_use]
pub fn load_source(source: JsValue, source_options: JsValue) -> JsValue {
    let load_start = date_now();
    let settle_load = move |result: Result<JsValue, JsValue>| {
        let duration = date_now() - load_start;
        match result {
            Ok(action) if action.is_function() => {
                callback(move || component_from_action(action, duration))
            }
            _ => callback(move || Promise::resolve(component(result, duration))),
        }
    };

    let source_load_promise =
        match try_host(move || invoke(source, JsValue::null(), &[source_options])) {
            Ok(value) if is_promise(value) => {
                let on_success = callback(move |value: mires::JsValue| settle_load(Ok(value)));
                let on_failure = callback(move |error: mires::JsValue| settle_load(Err(error)));
                suppress_unhandled_rejection(call(value, "then", &[on_success, on_failure]))
            }
            result => Promise::resolve(settle_load(result)).as_value(),
        };

    callback(move || {
        let finalize =
            callback(|finalize: mires::JsValue| invoke(finalize, JsValue::undefined(), &[]));
        call(source_load_promise, "then", &[finalize])
    })
}

fn component_from_action(action: JsValue, load_duration: f64) -> JsValue {
    let start = date_now();
    let finish = move |result| component(result, load_duration + date_now() - start);
    match try_host(move || invoke(action, JsValue::undefined(), &[])) {
        Ok(value) if is_promise(value) => {
            let on_success = callback(move |value: JsValue| finish(Ok(value)));
            let on_failure = callback(move |error: JsValue| finish(Err(error)));
            call(value, "then", &[on_success, on_failure])
        }
        result => Promise::resolve(finish(result)).as_value(),
    }
}

fn component(result: Result<JsValue, JsValue>, duration: f64) -> JsValue {
    let (field, value) = match result {
        Ok(value) => ("value", value),
        Err(error) => ("error", error),
    };
    JsObject::new()
        .with_prop(field, value)
        .with_prop("duration", duration.into())
        .as_value()
}

/// Starts all included sources and returns a reusable component collector.
#[must_use]
pub fn load_sources(
    sources: JsValue,
    source_options: JsValue,
    exclude_sources: JsValue,
    loop_release_interval: JsValue,
) -> JsFn<(), Promise> {
    let keys = object_keys(sources);
    let mut included = JsArray::new();
    for i in 0..keys.len() {
        let key = keys.get(i);
        if !array_includes(exclude_sources, key) {
            included.push(key);
        }
    }
    let interval = if loop_release_interval.is_undefined() {
        LOOP_RELEASE_INTERVAL
    } else {
        loop_release_interval.read::<f64>()
    };
    let getters = TypedPromise::from_future(async move {
        let mut values = JsArray::new();
        let mut last_release = date_now();
        for i in 0..included.len() {
            values.push(load_source(
                get_key(sources, included.get(i)),
                source_options,
            ));
            collection_break(&mut last_release, interval).await;
        }
        Ok(values)
    });
    let _observed = suppress_unhandled_rejection(getters.as_value());

    JsFn::new(move || {
        Promise::from_future(async move {
            let source_getters = getters.await?;
            let mut promises = JsArray::new();
            let mut last_release = date_now();
            for i in 0..source_getters.len() {
                let getter = source_getters.get(i).read::<JsFn<(), JsValue>>();
                promises.push(suppress_unhandled_rejection(getter.call(())));
                collection_break(&mut last_release, interval).await;
            }
            let assemble = callback(move |values: JsArray<JsValue>| {
                let result = object();
                for i in 0..included.len() {
                    set_key(result, included.get(i), values.get(i));
                }
                result
            });
            // Adopt Promise.all directly so the executor needn't retain the collector.
            Ok(call(promise_all(promises).as_value(), "then", &[assemble]))
        })
    })
}

fn array_includes(values: JsValue, needle: JsValue) -> bool {
    if values.is_undefined() || values.is_null() {
        return false;
    }
    for index_value in 0..length(values) {
        if index(values, index_value).strictly_equals(needle) {
            return true;
        }
    }
    false
}

/// Transforms a source while retaining its sync/async and one/two-stage shape.
#[must_use]
pub fn transform_source(source: JsValue, transform_value: JsValue) -> JsValue {
    callback(move |options: mires::JsValue| {
        let load_result = invoke(source, JsValue::undefined(), &[options]);
        transform_maybe_promise(load_result, transform_value, true)
    })
}

fn transform_maybe_promise(value: JsValue, transform: JsValue, allow_stage: bool) -> JsValue {
    if is_promise(value) {
        let callback =
            callback(move |value: mires::JsValue| transform_loaded(value, transform, allow_stage));
        return call(value, "then", &[callback]);
    }
    transform_loaded(value, transform, allow_stage)
}

fn transform_loaded(value: JsValue, transform: JsValue, allow_stage: bool) -> JsValue {
    if allow_stage && value.is_function() {
        return callback(move || {
            let result = invoke(value, JsValue::undefined(), &[]);
            transform_maybe_promise(result, transform, false)
        });
    }
    invoke(transform, JsValue::undefined(), &[value])
}

/// Builds the exact 42-key source object in declared order.
#[must_use]
pub fn make_sources() -> JsValue {
    let sources = object();
    let screen_state = crate::ScreenFrameState::new();
    for (index, name) in SOURCE_NAMES.iter().enumerate() {
        let source = source_callback(index, screen_state.clone());
        crate::api::set_function_name(source, SOURCE_FUNCTION_NAMES[index]);
        let arity = u32::from(matches!(*name, "webGlBasics" | "webGlExtensions"));
        crate::api::set_function_property(source, "length", arity.into());
        set(sources, name, source);
    }
    sources
}

fn source_callback(index: usize, screen_state: crate::ScreenFrameState) -> JsValue {
    macro_rules! source {
        ($function:path) => {{
            callback(move |options: mires::JsValue| $function(options))
        }};
    }
    match index {
        0 => source!(crate::source_user_agent_data),
        1 => source!(crate::source_fonts),
        2 => source!(crate::source_dom_blockers),
        3 => source!(crate::source_font_preferences),
        4 => source!(crate::source_audio),
        5 => callback(move |options: mires::JsValue| {
            crate::source_screen_frame_with_state(options, screen_state.clone())
        }),
        6 => source!(crate::source_canvas_for_collection),
        7 => source!(crate::source_os_cpu),
        8 => source!(crate::source_languages),
        9 => source!(crate::source_color_depth),
        10 => source!(crate::source_device_memory),
        11 => source!(crate::source_screen_resolution),
        12 => source!(crate::source_hardware_concurrency),
        13 => source!(crate::source_timezone),
        14 => source!(crate::source_session_storage),
        15 => source!(crate::source_local_storage),
        16 => source!(crate::source_indexed_db),
        17 => source!(crate::source_open_database),
        18 => source!(crate::source_cpu_class),
        19 => source!(crate::source_platform),
        20 => source!(crate::source_plugins),
        21 => source!(crate::source_touch_support),
        22 => source!(crate::source_vendor),
        23 => source!(crate::source_vendor_flavors),
        24 => source!(crate::source_cookies_enabled),
        25 => source!(crate::source_color_gamut),
        26 => source!(crate::source_inverted_colors),
        27 => source!(crate::source_forced_colors),
        28 => source!(crate::source_monochrome),
        29 => source!(crate::source_contrast),
        30 => source!(crate::source_reduced_motion),
        31 => source!(crate::source_reduced_transparency),
        32 => source!(crate::source_hdr),
        33 => source!(crate::source_math),
        34 => source!(crate::source_pdf_viewer_enabled),
        35 => source!(crate::source_architecture),
        36 => source!(crate::source_apple_pay),
        37 => source!(crate::source_private_click_measurement),
        38 => source!(crate::source_audio_base_latency),
        39 => source!(crate::source_date_time_locale),
        40 => callback(crate::source_web_gl_basics),
        41 => callback(crate::source_web_gl_extensions),
        _ => JsValue::undefined(),
    }
}
