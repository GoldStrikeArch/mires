//! Builds the companion `../client` crate into a browser/Node ES module using `mires-build`.
//!
//! - Set `MIRES_SKIP_BUILD=1` to skip compiling the JS bundle during pure host builds.
//! - When `cargo-mires` is not installed yet, `build_if_available()` emits a `cargo:warning` and
//!   returns `Ok(None)` so plain `cargo test` / `cargo check` still succeeds cleanly.

use std::env;
use std::path::PathBuf;

fn main() {
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    match mires_build::Crate::new("../client")
        .out_dir(out_dir.join("client"))
        .build_if_available()
        .expect("mires-build failed compiling ../client")
    {
        Some(artifacts) => {
            println!(
                "cargo:rustc-env=MIRES_CLIENT_BUNDLE={}",
                artifacts.program.display()
            );
        }
        None => {
            println!("cargo:rustc-env=MIRES_CLIENT_BUNDLE=");
        }
    }
}
