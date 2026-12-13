//! Shared wire formats, typed host intrinsics, and unified ES2018+ JS lexer for `mires`.
//!
//! Zero external dependencies so proc-macro crates (`js-macro`, `js-extern-macro`),
//! the rustc backend, `mires-object`, and `mires-link` share one canonical implementation without
//! pulling heavy crates into host proc-macro builds.

pub mod block;
pub mod descriptor;
pub mod export;
pub mod host;
pub mod jslex;
