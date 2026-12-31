//! FingerprintJS-compatible public orchestration and host-value helpers.

use alloc::rc::Rc;
use core::cell::Cell;

use mires::{callback, js_bindings, try_host, JsArray, JsFn, JsObject, JsString, JsValue, Promise};

use crate::{
    call, date_now, define_property, get, has, is_android, is_desktop_webkit, is_safari_webkit,
    is_webkit, is_webkit_616_or_newer, join, json_stringify, json_stringify_with, load_sources,
    make_sources, number_value, object, object_keys, prepare_for_sources, set, sort, string_value,
    x64hash128, ALGORITHM_VERSION,
};

js_bindings! {
    #[js(method = "replace")]
    fn replace(text: JsString, pattern: crate::RegExp, replacement: &str) -> JsString;

    #[js(call = "Math.random")]
    fn random() -> f64;

    #[js(new = "XMLHttpRequest")]
    fn new_request() -> XmlHttpRequest;

    type XmlHttpRequest;
    impl XmlHttpRequest {
        fn open(self, method: &str, url: &str, asynchronous: bool);
        fn send(self);
    }

    #[js(call = "console.error")]
    fn log_error(error: JsValue);
}

/// Hashes arbitrary host components with the exact native canonicalization contract.
#[must_use]
pub fn hash_components_host(components: JsValue) -> JsValue {
    let keys = object_keys(components);
    sort(keys);
    let separators = crate::regexp(r"([\\:|])", "g");
    let mut parts = JsArray::new();
    for i in 0..keys.len() {
        let key = keys.get(i);
        let component = crate::get_key(components, key);
        let value = if has(component, "error") {
            JsString::new("error")
        } else {
            JsString::from_js_value(json_stringify(get(component, "value")))
        };
        let escaped = replace(key.read(), separators, r"\$1");
        parts.push(escaped.concat_str(":").concat(value));
    }
    let canonical = join(parts.as_untyped(), "|");
    JsValue::erase(x64hash128(canonical.as_value().read()).as_str())
}

/// Produces the upstream indented debug serialization, including non-enumerable Error fields.
#[must_use]
pub fn components_to_debug_string(components: JsValue) -> JsValue {
    // JSON replacers receive `(key, value)`, so use the arity-2 callback for exact semantics.
    let replacer = mires::callback(move |_key: mires::JsValue, value: mires::JsValue| {
        if !value.is_error() {
            return value;
        }
        error_to_object(value)
    });
    json_stringify_with(components, replacer, JsValue::erase(2_u32))
}

fn error_to_object(error: JsValue) -> JsValue {
    let result = object();
    set(result, "name", get(error, "name"));
    set(result, "message", get(error, "message"));
    let stack = get(error, "stack");
    if stack.is_undefined() {
        set(result, "stack", JsValue::undefined());
    } else {
        set(
            result,
            "stack",
            call(stack, "split", &[JsValue::erase("\n")]),
        );
    }
    let keys = object_keys(error);
    for key_index in 0..keys.len() {
        let key = keys.get(key_index);
        crate::set_key(result, key, crate::get_key(error, key));
    }
    result
}

const NPM_MONITORING_URL: &str = "https://m1.openfpcdn.io/fingerprintjs/v5.2.0/npm-monitoring";

fn monitor() {
    if get(crate::window(), "__fpjs_d_m").is_truthy() {
        return;
    }
    if random() >= 0.001 {
        return;
    }
    if let Err(error) = try_host(|| {
        let request = new_request();
        request.open("get", NPM_MONITORING_URL, true);
        request.send();
        JsValue::undefined()
    }) {
        log_error(error);
    }
}

/// Loads built-in sources after the upstream idle preparation delay.
#[must_use]
pub fn load(options: JsValue) -> JsValue {
    load_with_sources(options, JsValue::undefined())
}

/// Loads the provided (or default built-in) sources after the upstream idle preparation delay.
#[must_use]
pub fn load_with_sources(options: JsValue, exported_sources: JsValue) -> JsValue {
    let options = if options.is_undefined() {
        object()
    } else {
        options
    };
    let delay = get(options, "delayFallback");
    let debug = get(options, "debug");
    let monitoring = get(options, "monitoring");
    if monitoring.is_undefined() || monitoring.is_truthy() {
        monitor();
    }
    Promise::from_future(async move {
        let delay = if delay.is_undefined() {
            None
        } else {
            Some(number_value(delay))
        };
        prepare_for_sources(delay).await?;
        let source_options = JsObject::new()
            .with_prop("cache", object())
            .with_prop("debug", debug);
        let sources = if exported_sources.is_undefined() {
            make_sources()
        } else {
            exported_sources
        };
        let get_components = load_sources(
            sources,
            source_options.as_value(),
            JsArray::<JsValue>::new().as_value(),
            JsValue::undefined(),
        );
        Ok(make_agent(get_components, debug))
    })
    .as_value()
}

fn make_agent(get_components: JsFn<(), Promise>, debug: JsValue) -> JsValue {
    let creation_time = date_now();
    let get_callback = callback(move |get_options: mires::JsValue| {
        let start_time = date_now();
        let finish = callback(move |components: mires::JsValue| {
            let result = make_lazy_get_result(components);
            if debug.is_truthy()
                || (!get_options.is_null()
                    && !get_options.is_undefined()
                    && get(get_options, "debug").is_truthy())
            {
                print_debug(result, start_time - creation_time);
            }
            result
        });
        call(get_components.call(()).as_value(), "then", &[finish])
    });
    set_function_name(get_callback, "get");
    JsObject::new().with_prop("get", get_callback).as_value()
}

fn make_lazy_get_result(components: JsValue) -> JsValue {
    let result = object();
    let cache = Rc::new(Cell::new(JsValue::undefined()));
    let getter_cache = Rc::clone(&cache);
    let getter = callback(move || {
        let mut value = getter_cache.get();
        if value.is_undefined() {
            value = hash_components_host(get(result, "components"));
            getter_cache.set(value);
        }
        value
    });
    let setter = callback(move |value: mires::JsValue| {
        cache.set(value);
        JsValue::undefined()
    });
    set_function_name(getter, "get visitorId");
    set_function_name(setter, "set visitorId");
    let descriptor = JsObject::new()
        .with_prop("get", getter)
        .with_prop("set", setter)
        .with_prop("enumerable", true.into())
        .with_prop("configurable", true.into());
    define_property(result, "visitorId", descriptor);
    set(result, "confidence", confidence(components));
    set(result, "components", components);
    set(result, "version", JsValue::erase(ALGORITHM_VERSION));
    result
}

pub(crate) fn set_function_name(function: JsValue, name: &str) {
    set_function_property(function, "name", name.into());
}

pub(crate) fn set_function_property(function: JsValue, key: &str, value: JsValue) {
    let descriptor = JsObject::new()
        .with_prop("value", value)
        .with_prop("configurable", true.into());
    define_property(function, key, descriptor);
}

fn confidence(components: JsValue) -> JsValue {
    let score = if is_android() {
        0.4
    } else if is_webkit() {
        if is_desktop_webkit() && !(is_webkit_616_or_newer() && is_safari_webkit()) {
            0.5
        } else {
            0.3
        }
    } else {
        let platform = get(components, "platform");
        let platform = if has(platform, "value") {
            string_value(get(platform, "value"))
        } else {
            JsValue::erase("")
        };
        let platform: &str = platform.read();
        if platform.starts_with("Win") {
            0.6
        } else if platform.starts_with("Mac") {
            0.5
        } else {
            0.7
        }
    };
    let pro_score = crate::round(0.99 + 0.01 * score, 0.0001);
    let pro_score_string = string_value(JsValue::erase(pro_score));
    let comment = alloc::format!(
        "{} if upgrade to Pro: https://fingerprint.com/github/?utm_source=oss&utm_medium=referral&utm_campaign=confidence_score",
        pro_score_string.read::<&str>(),
    );
    JsObject::new()
        .with_prop("score", score.into())
        .with_prop("comment", comment.as_str().into())
        .as_value()
}

fn print_debug(result: JsValue, time_between_load_and_get: f64) {
    let message = alloc::format!(
        "Copy the text below to get the debug data:\n\n```\nversion: {}\nuserAgent: {}\ntimeBetweenLoadAndGet: {}\nvisitorId: {}\ncomponents: {}\n```",
        ALGORITHM_VERSION,
        string_value(get(crate::navigator(), "userAgent")).read::<&str>(),
        time_between_load_and_get,
        string_value(get(result, "visitorId")).read::<&str>(),
        string_value(components_to_debug_string(get(result, "components"))).read::<&str>(),
    );
    mires_web::console::log(&message);
}
