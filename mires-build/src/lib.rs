//! Compiles Rust client crates and standalone `.rs` files to JavaScript from a Cargo build script.
//!
//! * [`Crate`] compiles a Cargo package. Guard against recursive builds with
//!   [`is_target_build`] when the client and host share a build script.
//!
//!   ```rust,no_run
//!   if mires_build::is_target_build() {
//!       return;
//!   }
//!   let client = mires_build::Crate::new("../client")
//!       .release()
//!       .emit_rust_module("client_assets.rs")
//!       .build()
//!       .unwrap();
//!   println!("built {}", client.program.display());
//!   ```
//!
//! * [`SingleFile`] compiles a standalone Rust source file without a Cargo manifest.
//!
//!   ```rust,no_run
//!   let script = mires_build::SingleFile::new("client/app.rs")
//!       .release()
//!       .edition("2024")
//!       .build()
//!       .unwrap();
//!   println!("built {}", script.program.display());
//!   ```
//!
//! The compiled program can then be embedded or served like any other generated
//! file, for example `include_str!(concat!(env!("OUT_DIR"), "/app.mjs"))`.
//!
//! # Setup
//!
//! Both builders invoke `cargo-mires`. Install the CLI first. [`Crate::auto_install`]
//! and [`SingleFile::auto_install`] let it fetch a missing toolchain bundle.
//! To use a local checkout, run `bash scripts/build.sh --locked` there and set
//! `MIRES_ROOT` to the checkout path when building the host.
//!
//! # Rebuilds
//!
//! Both [`Crate::build`] and [`SingleFile::build`] emit `cargo:rerun-if-changed`
//! and `cargo:rerun-if-env-changed` directives for the client's sources and
//! toolchain inputs. Emitting any such directive replaces Cargo's default rule of
//! rerunning on any change in the host package, so editing server code no longer
//! recompiles client JavaScript.

mod crate_build;
mod error;
mod options;

pub use crate_build::*;
pub use error::*;
pub use options::*;

#[cfg(test)]
mod tests;
