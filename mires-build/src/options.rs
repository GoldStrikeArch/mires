use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

pub use mires_config::{
    CfgSpec, DiscoverChunks, Edition, EntryRole, Modules as ModuleFormat, PanicFmt, PanicMode,
    Profile, RuntimeMode, Sha256Hex,
};

use crate::{BuildError, Result};

/// Environment variable overriding the Mires toolchain checkout or bundle root.
pub const TOOLCHAIN_ROOT_ENV: &str = "MIRES_ROOT";
/// Legacy alias for [`TOOLCHAIN_ROOT_ENV`].
pub const SPIKE_ROOT_ENV: &str = TOOLCHAIN_ROOT_ENV;
/// Environment variable selecting the build mode: unset (or `unwind`) is the default
/// `-Cpanic=unwind` build, `abort` the `-Cpanic=abort` override.
pub const PANIC_ENV: &str = "JSC_PANIC";
/// Environment variable enabling automatic toolchain download in `cargo-mires`.
pub const AUTO_INSTALL_ENV: &str = "MIRES_AUTO_INSTALL";

/// Read the [`PanicMode`] selected by [`PANIC_ENV`] in this process's environment.
///
/// # Errors
///
/// Returns `Err` when [`PANIC_ENV`] is set to anything but `abort` or `unwind`.
pub fn panic_mode_from_env() -> Result<PanicMode> {
    let value = env::var(PANIC_ENV).ok();
    PanicMode::parse_env(value.as_deref()).ok_or_else(|| BuildError::PanicMode {
        value: value.unwrap_or_default(),
    })
}

/// The parent directory of this package's manifest, which is the Mires checkout
/// root when built directly from a local repository checkout.
pub(crate) fn checkout_root() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir.parent().unwrap_or(manifest_dir).to_path_buf()
}

/// The codegen backend dylib's file name on supported platforms.
pub(crate) fn dylib_filename() -> Option<&'static str> {
    mires_config::dylib_filename_for_os(env::consts::OS)
}

/// Drop the environment Cargo set for this build script.
///
/// Nested compiler invocations ask for the pinned nightly explicitly, which an
/// inherited `RUSTUP_TOOLCHAIN` would silently override. The remaining Cargo and
/// rustc variables are cleared so they never shift nested fingerprints or
/// leak host settings into the client build.
pub(crate) fn scrub(command: &mut Command) {
    mires_config::scrub_cargo_env(command);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_strings_and_parsing_match_cli_contract() {
        let cases = [
            (Profile::Dev, "dev", "js-profile=dev"),
            (
                Profile::ReleaseSpeed,
                "release-speed",
                "js-profile=release-speed",
            ),
            (
                Profile::ReleaseSize,
                "release-size",
                "js-profile=release-size",
            ),
        ];
        for (profile, name, arg) in cases {
            assert_eq!(profile.as_str(), name);
            assert_eq!(profile.backend_arg(), arg);
            assert_eq!(Profile::parse(name), Some(profile));
        }
        assert_eq!(Profile::parse("release"), Some(Profile::ReleaseSpeed));
        assert_eq!(
            Profile::parse("release-balanced"),
            Some(Profile::ReleaseSpeed)
        );
        assert_eq!(Profile::parse("report"), None);
        assert_eq!(Profile::parse("unknown"), None);
    }

    #[test]
    fn runtime_mode_and_module_format_match_cli_contract() {
        assert_eq!(RuntimeMode::default(), RuntimeMode::External);
        for (mode, name) in [
            (RuntimeMode::External, "external"),
            (RuntimeMode::Inline, "inline"),
            (RuntimeMode::None, "none"),
        ] {
            assert_eq!(mode.as_str(), name);
            assert_eq!(RuntimeMode::parse(name), Some(mode));
        }
        assert_eq!(RuntimeMode::parse("invalid"), None);
        assert_eq!(ModuleFormat::Esm.as_str(), "esm");
        assert_eq!(ModuleFormat::Script.as_str(), "script");
    }

    #[test]
    fn panic_mode_names_the_two_build_modes() {
        assert_eq!(PanicMode::parse_env(None), Some(PanicMode::Unwind));
        assert_eq!(PanicMode::parse_env(Some("")), Some(PanicMode::Unwind));
        assert_eq!(
            PanicMode::parse_env(Some("unwind")),
            Some(PanicMode::Unwind)
        );
        assert_eq!(PanicMode::parse_env(Some("abort")), Some(PanicMode::Abort));
        assert_eq!(PanicMode::parse_env(Some("Unwind")), None);
        assert_eq!(PanicMode::parse("unwind"), Some(PanicMode::Unwind));
        assert_eq!(PanicMode::parse("abort"), Some(PanicMode::Abort));
        assert_eq!(PanicMode::parse(""), None);
        assert_eq!(PanicMode::Unwind.as_str(), "unwind");
        assert_eq!(PanicMode::Abort.as_str(), "abort");
        assert_eq!(PanicMode::Abort.target_name(), "wasm32-unknown-unknown");
        assert_eq!(PanicMode::Unwind.target_name(), "mires32-unwind");
    }

    #[test]
    fn discover_chunks_strings_and_parsing_match_cli_contract() {
        assert_eq!(DiscoverChunks::default(), DiscoverChunks::Auto);
        for (mode, name) in [
            (DiscoverChunks::Auto, "auto"),
            (DiscoverChunks::On, "on"),
            (DiscoverChunks::Off, "off"),
        ] {
            assert_eq!(mode.as_str(), name);
            assert_eq!(mode.to_string(), name);
            assert_eq!(DiscoverChunks::parse(name), Some(mode));
        }
        assert_eq!(DiscoverChunks::parse("invalid"), None);
    }
}
