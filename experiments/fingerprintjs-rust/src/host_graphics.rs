//! Native canvas and WebGL operations shared by the graphics entropy sources.

use alloc::rc::Rc;
use core::cell::Cell;

use mires::{callback, try_host, JsArray, JsObject, JsString, JsValue};

use crate::{call, get, get_key, object_keys, set, string_value};

pub fn join_as_strings(parts: &[JsValue]) -> JsValue {
    parts
        .iter()
        .fold(JsString::new(""), |text, &part| {
            text.concat(JsString::from_js_value(part))
        })
        .as_value()
}

/// Converts an optional host value like `value?.toString() || ''` for WebGL primitives.
pub fn webgl_string(value: JsValue) -> JsValue {
    if value.is_null() || value.is_undefined() {
        JsValue::erase("")
    } else {
        let value = string_value(value);
        if value.is_truthy() {
            value
        } else {
            JsValue::erase("")
        }
    }
}

/// Returns the uppercase constant-like own keys on an object's immediate prototype.
pub fn constants_from_prototype(value: JsValue) -> JsArray<JsValue> {
    let keys = object_keys(get(value, "__proto__"));
    let mut constants = JsArray::new();
    for i in 0..keys.len() {
        let key = keys.get(i);
        if is_constant_like(key.read()) {
            constants.push(key);
        }
    }
    constants
}

/// Matches FingerprintJS's `/[^A-Z0-9_x]/` constant-name filter.
pub fn is_constant_like(key: &str) -> bool {
    key.bytes().all(|byte| {
        byte.is_ascii_uppercase() || byte.is_ascii_digit() || matches!(byte, b'_' | b'x')
    })
}

/// Creates and caches the v5.2.0 WebGL 1 context.
pub fn cached_webgl_context(cache: JsValue) -> JsValue {
    let cached = get(cache, "webgl");
    if cached.is_truthy() {
        return get(cached, "context");
    }

    let canvas = mires_web::create_element("canvas").as_value();
    let context = Rc::new(Cell::new(JsValue::undefined()));
    let error_context = Rc::clone(&context);
    let on_error = callback(move || {
        error_context.set(JsValue::undefined());
        JsValue::undefined()
    });
    let _ = call(
        canvas,
        "addEventListener",
        &[JsValue::erase("webglCreateContextError"), on_error],
    );

    for context_type in ["webgl", "experimental-webgl"] {
        if let Ok(value) =
            try_host(move || call(canvas, "getContext", &[JsValue::erase(context_type)]))
        {
            context.set(value);
        }
        if context.get().is_truthy() {
            break;
        }
    }

    let context = context.get();
    let entry = JsObject::new().with_prop("context", context);
    set(cache, "webgl", entry.as_value());
    context
}

/// Reads a computed property without converting its key to Rust.
pub fn computed(value: JsValue, key: JsValue) -> JsValue {
    get_key(value, key)
}

#[cfg(test)]
mod tests {
    use super::is_constant_like;

    #[test]
    fn matches_upstream_constant_filter() {
        for accepted in [
            "",
            "VERSION",
            "TEXTURE_2D",
            "MAX_3D_TEXTURE_SIZE",
            "UNPACK_COLORSPACE_CONVERSION_WEBGL",
            "x",
        ] {
            assert!(is_constant_like(accepted), "{accepted}");
        }

        for rejected in ["getParameter", "drawingBufferWidth", "WEBGL-debug", "RGB8!"] {
            assert!(!is_constant_like(rejected), "{rejected}");
        }
    }
}
