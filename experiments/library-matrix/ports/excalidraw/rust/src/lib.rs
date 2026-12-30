//! The scene logic of Excalidraw in Rust, compiled to JavaScript by mires. `program` drives it as
//! `libraries/excalidraw/program.mjs` drives the npm packages.

#![forbid(unsafe_code)]

mod element;
mod geometry;
mod gesture;
mod history;
mod program;
mod scene;

use mires::js_export;

use crate::program::{Input, Output};

#[js_export]
pub fn matrix_run(input: Input) -> Output {
    program::run(&input)
}
