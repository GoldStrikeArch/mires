//! Builds the companion `../client` crate into a browser/Node ES module using `mires-build`.
//!
//! - Set `MIRES_SKIP_CLIENT_BUILD=1` to skip compiling the JS bundle during pure host builds.
//! - When `cargo-mires` is not yet built or on `PATH`, emits a warning and an empty
//!   `MIRES_CLIENT_BUNDLE` env var so plain `cargo test` still succeeds cleanly.

use std::env;
use std::path::{Path, PathBuf};

const SKIP_CLIENT_ENV: &str = "MIRES_SKIP_CLIENT_BUILD";

fn main() {
    println!("cargo:rerun-if-env-changed={SKIP_CLIENT_ENV}");

    if is_truthy_env(SKIP_CLIENT_ENV) {
        println!("cargo:rustc-env=MIRES_CLIENT_BUNDLE=");
        return;
    }

    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap_or_else(|| ".".into()));
    let repo_root = manifest_dir.join("../../..");

    if !has_cargo_mires(&repo_root) {
        println!(
            "cargo:warning=cargo-mires not found; skipping automatic ../client JS bundle build \
             (build `cargo-mires` or set {SKIP_CLIENT_ENV}=1 to opt out)"
        );
        println!("cargo:rustc-env=MIRES_CLIENT_BUNDLE=");
        return;
    }

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    let artifacts = mires_build::Crate::new("../client")
        .out_dir(out_dir.join("client"))
        .build()
        .expect("mires-build failed compiling ../client");

    println!(
        "cargo:rustc-env=MIRES_CLIENT_BUNDLE={}",
        artifacts.program.display()
    );
}

fn is_truthy_env(key: &str) -> bool {
    env::var(key).ok().is_some_and(|val| {
        matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

fn has_cargo_mires(repo_root: &Path) -> bool {
    let bin = if cfg!(target_os = "windows") {
        "cargo-mires.exe"
    } else {
        "cargo-mires"
    };

    if repo_root.join("target").join("release").join(bin).is_file()
        || repo_root.join("target").join("debug").join(bin).is_file()
    {
        return true;
    }

    env::var_os("PATH")
        .is_some_and(|paths| env::split_paths(&paths).any(|dir| dir.join(bin).is_file()))
}
