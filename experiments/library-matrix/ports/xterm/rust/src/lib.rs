//! The xterm.js 6.0.0 terminal core in Rust, compiled to JavaScript by mires. `program` drives it
//! as `libraries/xterm/program.mjs` drives the npm package.

#![forbid(unsafe_code)]

mod buffer;
mod input;
mod parser;
mod program;
mod terminal;

use mires::js_export;

use crate::program::{Input, Output};

#[js_export]
pub fn matrix_run(input: Input) -> Output {
    program::run(&input)
}
