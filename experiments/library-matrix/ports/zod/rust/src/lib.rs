//! Zod 4.6.7's core parsing. `run` does what libraries/zod/program.mjs does.
#![forbid(unsafe_code)]

mod build;
mod checks;
mod containers;
mod digest;
mod functions;
mod host;
mod issue;
mod lazy_prop;
mod memo;
mod merge;
mod messages;
mod object;
mod ordered;
mod parse;
mod record;
mod schema;
mod union;

use mires::{js_export, JsValue};

use crate::build::Builder;
use crate::digest::{failure, mix, mix_issues, mix_value, record, success};

#[js_export]
pub fn matrix_run(input: JsValue) -> JsValue {
    let option = |key, default| host::get(input, key).try_read::<f64>().unwrap_or(default) as i32;
    let (repeat, salt) = (option("repeat", 1.0), option("salt", 0.0));
    let detail = host::get(input, "detail").is_truthy();
    let (_definitions, schema) = Builder::build(input);
    let values = host::get(input, "values");
    let results = host::new_array(0);
    let (mut valid, mut invalid, mut issue_count) = (0, 0, 0);
    let mut data = mix(-2_128_831_035, salt);
    let mut errors = data;
    for _ in 0..repeat {
        for value in host::elements(values) {
            match parse::safe_parse(&schema, value) {
                Ok(output) => {
                    valid += 1;
                    data = mix_value(data, output);
                    if detail {
                        host::push(results, success(output));
                    }
                }
                Err(issues) => {
                    invalid += 1;
                    issue_count += issues.len();
                    errors = mix_issues(errors, &issues);
                    if detail {
                        host::push(results, failure(&issues));
                    }
                }
            }
        }
    }
    let summary = record([
        ("valid", valid.into()),
        ("invalid", invalid.into()),
        ("issues", issue_count.into()),
        ("data", data.into()),
        ("errors", errors.into()),
    ]);
    if detail {
        host::set(summary, "results", results);
    }
    summary
}
