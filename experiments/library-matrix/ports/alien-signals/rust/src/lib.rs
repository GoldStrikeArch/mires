//! alien-signals 3.2.1 (`signal`, `computed`, `effect`, `effectScope`, `startBatch`, `endBatch`) in
//! Rust, compiled to JavaScript by mires. `graph` holds the arenas and the part of `system.ts` that
//! never calls user code, `runtime` the rest, `program` the seeded driver of the reference.
//!
//! `matrix_run` is re-exported as `run` by the builder's facade.

#![forbid(unsafe_code)]

extern crate alloc;

mod graph;
mod program;
mod runtime;

use mires::{js_bindings, js_export, JsValue};
use program::Input;

js_bindings! {
    #[js(call = "Reflect.get")]
    fn property(target: JsValue, key: JsValue) -> JsValue;

    #[js(new = "Array")]
    fn new_array(len: usize) -> JsValue;

    #[js(index_set)]
    fn set_value(target: JsValue, index: usize, value: JsValue);

    #[js(index_set)]
    fn set_i32(target: JsValue, index: usize, value: i32);
}

fn int(input: JsValue, key: &str) -> i32 {
    property(input, JsValue::erase(key)).read::<f64>() as i32
}

fn size(input: JsValue, key: &str) -> usize {
    property(input, JsValue::erase(key)).read::<f64>() as usize
}

fn write_rows(rows: &[Vec<i32>]) -> JsValue {
    let out = new_array(rows.len());
    for (i, row) in rows.iter().enumerate() {
        let values = new_array(row.len());
        for (j, &value) in row.iter().enumerate() {
            set_i32(values, j, value);
        }
        set_value(out, i, values);
    }
    out
}

#[js_export]
pub fn matrix_run(input: JsValue) -> JsValue {
    write_rows(&program::run(&Input {
        seed: int(input, "seed"),
        salt: int(input, "salt"),
        width: size(input, "width"),
        layers: size(input, "layers"),
        scopes: size(input, "scopes"),
        effects: size(input, "effects"),
        steps: size(input, "steps"),
        writes: size(input, "writes"),
        churn: size(input, "churn"),
        detail: property(input, JsValue::erase("detail")).is_truthy(),
    }))
}
