//! Compiles Rust client crates and standalone `.rs` files to JavaScript from a Cargo build script.
//!
//! Two builders cover how a host Cargo crate embeds Rust-compiled JavaScript:
//!
//! * [`Crate`] compiles a full Cargo package (with its own `Cargo.toml`, `std`,
//!   `alloc`, and crates.io dependencies) via `cargo-mires build --message-format=json`,
//!   defaulting to self-contained ES modules with inline runtime, `.d.ts`
//!   declarations, source maps, and an isolated `--target-dir`:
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
//! * [`SingleFile`] compiles a standalone `.rs` source file directly via
//!   `cargo-mires compile --message-format=json`, working outside a local Mires
//!   checkout and emitting `cargo:rerun-if-changed` for the input `.rs` file:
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
//! For installed users, install `cargo-mires` (e.g. via `cargo binstall cargo-mires`
//! or `cargo install cargo-mires`). [`Crate::build`] and [`SingleFile::build`] invoke
//! `cargo-mires`, which resolves its managed toolchain cache automatically (or
//! downloads a prebuilt toolchain bundle when [`Crate::auto_install`] or
//! [`SingleFile::auto_install`] is enabled).
//!
//! From a local Mires checkout, build the compiler backend and `cargo-mires` once:
//!
//! ```sh
//! scripts/build.sh                      # the codegen backend + mires-link
//! cargo build --release -p cargo-mires  # the pure-Rust CLI driver
//! ```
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
