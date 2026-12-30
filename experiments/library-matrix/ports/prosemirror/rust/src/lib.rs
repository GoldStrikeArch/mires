//! The ProseMirror document model and transforms in Rust, compiled to JavaScript by mires. `program`
//! drives them as `libraries/prosemirror/program.mjs` drives the npm packages.

#![forbid(unsafe_code)]

mod model;
mod program;
mod transform;

use mires::js_export;

use crate::program::{Input, Output};

#[js_export]
pub fn matrix_run(input: Input) -> Output {
    program::run(&input)
}
