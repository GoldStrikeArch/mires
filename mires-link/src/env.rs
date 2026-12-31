//! Single-source-of-truth environment access for `mires-link`.
//!
//! Every linker environment switch is enumerated in [`mires_config::EnvKnob`] and read through
//! this module so daemon forwarding/stickiness, partition/ThinLTO cache key hashing, disk-cache
//! bypass rules, and boolean truthiness parsing share one canonical definition.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::PathBuf;

use mires_config::parse_env_tristate;
pub(crate) use mires_config::{parse_env_bool, EnvKnob};
use mires_object::jir::hash::Hasher128;

/// Environment variable pointing client `mires-link` invocations at a running daemon socket.
pub(crate) const ENV_DAEMON_SOCK: &str = "MIRES_DAEMON_SOCK";

/// Environment variable that bypasses the linker daemon when set to a truthy value (e.g. `"1"`).
pub(crate) const ENV_DAEMON_DISABLE: &str = "MIRES_DAEMON_DISABLE";

/// Internal lifecycle flag set by the one-shot `mires-link` CLI binary (`--manifest` / `--link`)
/// so the OS reclaims whole-program arenas on clean exit.
pub(crate) const ENV_LINK_ONESHOT_EXIT: &str = "MIRES_LINK_ONESHOT_EXIT";

/// Environment variable enabling automatic per-export React Server/Client splitting for mixed
/// primary ES modules (`cargo-mires --use-client` / `mires-link --rsc-split`).
pub(crate) const ENV_RSC_SPLIT: &str = "MIRES_RSC_SPLIT";

/// Environment variable listing newline-delimited external/local import specifiers known to be
/// React Client modules (`"use client"`), forwarded from `cargo-mires` or CLI callers.
pub(crate) const ENV_RSC_CLIENT_SPECIFIERS: &str = "MIRES_RSC_CLIENT_SPECIFIERS";

/// Environment variable pointing to a UTF-8 file of newline-delimited React Client module
/// specifiers (`"use client"`), avoiding OS `E2BIG` limits when hundreds of local client modules
/// exist.
pub(crate) const ENV_RSC_CLIENT_SPECIFIERS_FILE: &str = "MIRES_RSC_CLIENT_SPECIFIERS_FILE";

/// Environment variable listing newline-delimited local project directories searched when
/// inspecting relative JS/TS/TSX imports for a leading `"use client"` directive.
pub(crate) const ENV_RSC_LOCAL_DIRS: &str = "MIRES_RSC_LOCAL_DIRS";

#[expect(
    clippy::disallowed_methods,
    reason = "crate::env is the sole sanctioned environment-read seam in mires-link"
)]
fn read_raw(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

#[expect(
    clippy::disallowed_methods,
    reason = "crate::env is the sole sanctioned environment-read seam in mires-link"
)]
fn read_raw_os(name: &str) -> Option<OsString> {
    std::env::var_os(name)
}

/// Reads a registered [`EnvKnob`] as a UTF-8 `String`, returning `None` if unset or non-UTF-8.
#[must_use]
pub(crate) fn read_knob(knob: EnvKnob) -> Option<String> {
    read_raw(knob.name())
}

/// Reads a registered [`EnvKnob`] as an [`OsString`], returning `None` if unset.
#[must_use]
pub(crate) fn read_knob_os(knob: EnvKnob) -> Option<OsString> {
    read_raw_os(knob.name())
}

/// Parses a registered [`EnvKnob`] using the canonical tristate boolean grammar
/// (`"1"|"true"|"on"|"yes"` -> `Some(true)`, `"0"|"false"|"off"|"no"` -> `Some(false)`).
#[must_use]
pub(crate) fn read_bool_knob(knob: EnvKnob) -> Option<bool> {
    parse_env_tristate(read_knob(knob).as_deref())
}

/// Canonical loose toggle predicate backed by [`parse_env_bool`].
///
/// Empty/whitespace strings and explicit falsy values (`"0"`, `"false"`, `"off"`, `"no"`,
/// case-insensitive) return `false`. Explicit truthy values and non-empty selector/mode strings
/// (such as `"2"`, `"verbose"`, `"table"`, `"json"`, `"slice-iterator"`, or a function filter)
/// return `true`.
#[must_use]
pub(crate) fn is_truthy_or_selector(raw: &str) -> bool {
    let trimmed = raw.trim();
    !trimmed.is_empty() && parse_env_bool(trimmed) != Some(false)
}

/// Returns `true` when `knob` is set to a non-empty, non-falsy value.
#[must_use]
pub(crate) fn knob_enabled(knob: EnvKnob) -> bool {
    read_knob(knob).is_some_and(|raw| is_truthy_or_selector(&raw))
}

/// Returns `true` when `MIRES_DAEMON_DISABLE` is set to a truthy value.
#[must_use]
pub(crate) fn daemon_disabled() -> bool {
    read_raw(ENV_DAEMON_DISABLE).is_some_and(|raw| is_truthy_or_selector(&raw))
}

/// Reads a non-empty daemon socket path from `MIRES_DAEMON_SOCK`, if configured.
#[must_use]
pub(crate) fn daemon_socket_path() -> Option<PathBuf> {
    read_raw_os(ENV_DAEMON_SOCK)
        .filter(|val| !val.is_empty())
        .map(PathBuf::from)
}

/// Returns `true` when `MIRES_LINK_ONESHOT_EXIT` is set to a truthy value (`"1"`).
#[must_use]
pub(crate) fn oneshot_exit_enabled() -> bool {
    read_raw(ENV_LINK_ONESHOT_EXIT).is_some_and(|raw| parse_env_bool(&raw) == Some(true))
}

/// Parsed `MIRES_RSC_SPLIT` mode controlling automatic React Server/Client boundary placement.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum RscSplitMode {
    /// Disabled (`MIRES_RSC_SPLIT` unset or falsy).
    #[default]
    Off,
    /// Automatic per-export splitting (`MIRES_RSC_SPLIT=1|true|on|yes|auto`):
    /// splits mixed primary exports into server barrel + `<crate>.client.<ext>` while keeping
    /// pure-Rust crates as Server Components.
    Auto,
    /// Explicit primary `"use client";` (`MIRES_RSC_SPLIT=always`):
    /// keeps the primary module tagged `"use client";` (preserving third-party hook wrappers like
    /// `zustand`/`swr` alongside React components) unless a primary export reaches
    /// `react-dom/server` or all client exports are isolated into manual chunks.
    AlwaysPrimary,
}

impl RscSplitMode {
    #[must_use]
    pub(crate) const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    #[must_use]
    pub(crate) const fn from_bool(enabled: bool) -> Self {
        if enabled {
            Self::Auto
        } else {
            Self::Off
        }
    }
}

/// Parses a raw `MIRES_RSC_SPLIT` environment value into [`RscSplitMode`].
#[must_use]
pub(crate) fn parse_rsc_split_mode(raw: &str) -> RscSplitMode {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("always") {
        return RscSplitMode::AlwaysPrimary;
    }
    if trimmed.eq_ignore_ascii_case("auto") || parse_env_bool(trimmed) == Some(true) {
        return RscSplitMode::Auto;
    }
    RscSplitMode::Off
}

/// Reads the raw `MIRES_RSC_SPLIT` environment variable, if set.
#[must_use]
pub(crate) fn read_rsc_split_raw() -> Option<String> {
    read_raw(ENV_RSC_SPLIT)
}

/// Reads the parsed [`RscSplitMode`] from `MIRES_RSC_SPLIT`.
#[must_use]
pub(crate) fn rsc_split_mode() -> RscSplitMode {
    read_raw(ENV_RSC_SPLIT)
        .as_deref()
        .map(parse_rsc_split_mode)
        .unwrap_or(RscSplitMode::Off)
}

/// Reads the raw `MIRES_RSC_CLIENT_SPECIFIERS` environment variable, if set.
#[must_use]
pub(crate) fn read_rsc_client_specifiers_raw() -> Option<String> {
    read_raw(ENV_RSC_CLIENT_SPECIFIERS)
}

/// Reads the raw `MIRES_RSC_CLIENT_SPECIFIERS_FILE` environment variable, if set.
#[must_use]
pub(crate) fn read_rsc_client_specifiers_file_raw() -> Option<String> {
    read_raw(ENV_RSC_CLIENT_SPECIFIERS_FILE)
}

/// Parses newline-delimited client module specifiers into a deterministic sorted set.
#[must_use]
pub(crate) fn parse_rsc_client_specifiers(raw: &str) -> std::collections::BTreeSet<String> {
    raw.lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Merges inline `MIRES_RSC_CLIENT_SPECIFIERS` with file-backed `MIRES_RSC_CLIENT_SPECIFIERS_FILE`
/// (resolving relative file paths against `base_dir` when provided).
pub(crate) fn resolve_rsc_client_specifiers(
    inline_raw: Option<&str>,
    file_raw: Option<&str>,
    base_dir: Option<&std::path::Path>,
) -> Result<std::collections::BTreeSet<String>, String> {
    let mut specs = inline_raw
        .map(parse_rsc_client_specifiers)
        .unwrap_or_default();
    if let Some(trimmed) = file_raw.map(str::trim).filter(|s| !s.is_empty()) {
        let raw_path = PathBuf::from(trimmed);
        let path = if raw_path.is_relative() {
            base_dir.map_or(raw_path.clone(), |dir| dir.join(&raw_path))
        } else {
            raw_path
        };
        let contents = std::fs::read_to_string(&path).map_err(|err| {
            format!(
                "failed to read `{}` from `{ENV_RSC_CLIENT_SPECIFIERS_FILE}`: {err}",
                path.display()
            )
        })?;
        specs.extend(parse_rsc_client_specifiers(&contents));
    }
    Ok(specs)
}

/// Reads `MIRES_RSC_CLIENT_SPECIFIERS` and `MIRES_RSC_CLIENT_SPECIFIERS_FILE` from the current
/// environment.
pub(crate) fn rsc_client_specifiers() -> Result<std::collections::BTreeSet<String>, String> {
    resolve_rsc_client_specifiers(
        read_rsc_client_specifiers_raw().as_deref(),
        read_rsc_client_specifiers_file_raw().as_deref(),
        None,
    )
}

/// Reads the raw `MIRES_RSC_LOCAL_DIRS` environment variable, if set.
#[must_use]
pub(crate) fn read_rsc_local_dirs_raw() -> Option<String> {
    read_raw(ENV_RSC_LOCAL_DIRS)
}

/// Parses newline-delimited local search directories for `"use client"` module inspection.
#[must_use]
pub(crate) fn parse_rsc_local_dirs(raw: &str) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    for line in raw.lines().map(str::trim).filter(|s| !s.is_empty()) {
        let path = PathBuf::from(line);
        if !dirs.contains(&path) {
            dirs.push(path);
        }
    }
    dirs
}

/// Reads `MIRES_RSC_LOCAL_DIRS` from the current environment.
#[must_use]
pub(crate) fn rsc_local_dirs() -> Vec<PathBuf> {
    read_rsc_local_dirs_raw()
        .as_deref()
        .map(parse_rsc_local_dirs)
        .unwrap_or_default()
}

/// Reads a test-harness environment variable not registered in [`EnvKnob`]
/// (e.g. `MIRES_SSA_FIXTURES`, `MIRES_SSA_FUZZ_SEEDS`).
#[cfg(test)]
#[must_use]
pub(crate) fn read_test_var(name: &str) -> Option<String> {
    read_raw(name)
}

/// Reads an OS-string test-harness environment variable not registered in [`EnvKnob`]
/// (e.g. `MIRES_INVOKE_CAPTURE`).
#[cfg(test)]
#[must_use]
pub(crate) fn read_test_var_os(name: &str) -> Option<OsString> {
    read_raw_os(name)
}

/// Deterministic snapshot of all [`EnvKnob`] values observed for one link step.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct LinkEnv {
    values: BTreeMap<EnvKnob, String>,
}

impl LinkEnv {
    /// Captures all currently set [`EnvKnob`] values from the process environment.
    #[must_use]
    pub(crate) fn capture() -> Self {
        let mut values = BTreeMap::new();
        for &knob in EnvKnob::ALL {
            if let Some(val) = read_knob(knob) {
                values.insert(knob, val);
            }
        }
        Self { values }
    }

    /// Builds a [`LinkEnv`] from an explicit map for deterministic unit tests.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn from_map(values: BTreeMap<EnvKnob, String>) -> Self {
        Self { values }
    }

    /// Mixes every [`EnvKnob::in_cache_key`] knob into `hasher` in canonical [`EnvKnob::ALL`]
    /// order so changing any codegen-affecting knob invalidates partition and ThinLTO cache keys.
    pub(crate) fn hash_codegen_into(&self, hasher: &mut Hasher128) {
        hasher.write(b"mires.link_env.codegen.v1\0");
        for &knob in EnvKnob::ALL {
            if !knob.in_cache_key() {
                continue;
            }
            let name = knob.name().as_bytes();
            hasher.write(&(name.len() as u64).to_le_bytes());
            hasher.write(name);
            match self.values.get(&knob) {
                Some(val) => {
                    hasher.write(&[1]);
                    let bytes = val.as_bytes();
                    hasher.write(&(bytes.len() as u64).to_le_bytes());
                    hasher.write(bytes);
                }
                None => hasher.write(&[0]),
            }
        }
    }

    /// Returns `true` when any [`EnvKnob::bypasses_disk_cache`] knob is active in this snapshot.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn bypasses_disk_cache(&self) -> bool {
        EnvKnob::ALL.iter().copied().any(|knob| {
            knob.bypasses_disk_cache()
                && self
                    .values
                    .get(&knob)
                    .is_some_and(|raw| is_truthy_or_selector(raw))
        })
    }
}

/// Returns `true` when any [`EnvKnob::bypasses_disk_cache`] switch is active in the current
/// process environment.
#[must_use]
pub(crate) fn disk_cache_bypassed_by_env() -> bool {
    EnvKnob::ALL
        .iter()
        .copied()
        .any(|knob| knob.bypasses_disk_cache() && knob_enabled(knob))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_object::jir::hash::Hash128;

    fn codegen_hash(env: &LinkEnv) -> Hash128 {
        let mut h = Hasher128::new();
        env.hash_codegen_into(&mut h);
        h.finish()
    }

    #[test]
    fn hash_codegen_into_distinguishes_every_cache_keyed_knob_and_ignores_non_keyed() {
        let base = LinkEnv::default();
        let base_hash = codegen_hash(&base);

        for &knob in EnvKnob::ALL {
            let mut map = BTreeMap::new();
            map.insert(knob, "1".to_owned());
            let env = LinkEnv::from_map(map);
            let h = codegen_hash(&env);
            if knob.in_cache_key() {
                assert_ne!(
                    h, base_hash,
                    "cache-keyed knob {knob} must alter LinkEnv::hash_codegen_into"
                );
            } else {
                assert_eq!(
                    h, base_hash,
                    "non-cache-keyed knob {knob} must not alter LinkEnv::hash_codegen_into"
                );
            }
        }

        // Explicitly confirm the 6 previously missing codegen knobs + MIRES_FAT_STR_REGION.
        for knob in [
            EnvKnob::ThinLto,
            EnvKnob::FatStrRegion,
            EnvKnob::World2Raw,
            EnvKnob::Utf16Str,
            EnvKnob::HostStr,
            EnvKnob::FastDev,
            EnvKnob::NativeVec,
            EnvKnob::NativeString,
            EnvKnob::UnboxedBox,
            EnvKnob::DisableRcCell,
        ] {
            let mut map_a = BTreeMap::new();
            map_a.insert(knob, "off".to_owned());
            let mut map_b = BTreeMap::new();
            map_b.insert(knob, "on".to_owned());
            assert_ne!(
                codegen_hash(&LinkEnv::from_map(map_a)),
                codegen_hash(&LinkEnv::from_map(map_b)),
                "different values of {knob} must produce distinct digests"
            );
        }
    }

    #[test]
    fn bypasses_disk_cache_honors_truthiness_and_selectors_for_every_bypass_knob() {
        assert!(!LinkEnv::default().bypasses_disk_cache());

        for &knob in EnvKnob::ALL {
            let mut active = BTreeMap::new();
            active.insert(knob, "1".to_owned());
            let expected = knob.bypasses_disk_cache();
            assert_eq!(
                LinkEnv::from_map(active).bypasses_disk_cache(),
                expected,
                "knob={knob}"
            );

            // Explicit falsy or empty values must never spuriously bypass disk cache.
            for falsy in ["", "  ", "0", "false", "FALSE", "off", "OFF", "no", "NO"] {
                let mut map = BTreeMap::new();
                map.insert(knob, falsy.to_owned());
                assert!(
                    !LinkEnv::from_map(map).bypasses_disk_cache(),
                    "knob={knob} raw={falsy:?} must not bypass disk cache"
                );
            }
        }

        // Non-boolean selector / mode values on bypass knobs must still bypass disk cache.
        for (knob, selector) in [
            (EnvKnob::Bisect, "v:inline:01"),
            (EnvKnob::Bisect, "range:none"),
            (EnvKnob::Bisect, "all:!=demo::foo"),
            (EnvKnob::WitnessFault, "slice-iterator"),
            (EnvKnob::JirAbiFault, "demo::foo"),
            (EnvKnob::OptDebugFunc, "demo::bar"),
            (EnvKnob::ReactReport, "table"),
            (EnvKnob::ReactReport, "json"),
            (EnvKnob::DynamicWitness, "true"),
        ] {
            let mut map = BTreeMap::new();
            map.insert(knob, selector.to_owned());
            assert!(
                LinkEnv::from_map(map).bypasses_disk_cache(),
                "{knob}={selector} must bypass disk cache"
            );
        }
    }

    #[test]
    fn is_truthy_or_selector_follows_canonical_grammar() {
        for truthy in [
            "1", "true", "ON", "yes", "2", "verbose", "table", "foo::bar",
        ] {
            assert!(is_truthy_or_selector(truthy), "raw={truthy:?}");
        }
        for falsy in ["", " \t\n", "0", "false", "False", "off", "OFF", "no", "NO"] {
            assert!(!is_truthy_or_selector(falsy), "raw={falsy:?}");
        }
    }

    #[test]
    fn resolve_rsc_client_specifiers_round_trips_500_file_backed_entries() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "mires_link_rsc_specs_file_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file_name = "specifiers.txt";
        let file_path = dir.join(file_name);

        let expected: std::collections::BTreeSet<String> = (0..500)
            .map(|i| format!("./components/mod_{i:03}/widget_{i:03}.tsx"))
            .collect();
        let content = expected
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(&file_path, &content).unwrap();

        // Relative path resolved against `base_dir`, merged with an inline entry.
        let merged = resolve_rsc_client_specifiers(
            Some("@/inline/client_hook"),
            Some(file_name),
            Some(&dir),
        )
        .expect("file-backed specifiers must load");
        assert_eq!(merged.len(), 501);
        assert!(merged.contains("@/inline/client_hook"));
        for spec in &expected {
            assert!(merged.contains(spec), "missing specifier {spec}");
        }

        // Missing file reports an actionable error instead of silently succeeding.
        let err = resolve_rsc_client_specifiers(None, Some("does-not-exist.txt"), Some(&dir))
            .expect_err("missing specifiers file must fail");
        assert!(err.contains(ENV_RSC_CLIENT_SPECIFIERS_FILE), "{err}");

        if std::fs::remove_dir_all(&dir).is_err() {
            // Best-effort temp cleanup.
        }
    }

    #[test]
    fn parse_rsc_split_mode_distinguishes_off_auto_and_always() {
        assert_eq!(parse_rsc_split_mode("0"), RscSplitMode::Off);
        assert_eq!(parse_rsc_split_mode("false"), RscSplitMode::Off);
        assert_eq!(parse_rsc_split_mode("off"), RscSplitMode::Off);
        assert_eq!(parse_rsc_split_mode(""), RscSplitMode::Off);
        assert_eq!(parse_rsc_split_mode("1"), RscSplitMode::Auto);
        assert_eq!(parse_rsc_split_mode("true"), RscSplitMode::Auto);
        assert_eq!(parse_rsc_split_mode("auto"), RscSplitMode::Auto);
        assert_eq!(parse_rsc_split_mode("AUTO"), RscSplitMode::Auto);
        assert_eq!(parse_rsc_split_mode("always"), RscSplitMode::AlwaysPrimary);
        assert_eq!(parse_rsc_split_mode("ALWAYS"), RscSplitMode::AlwaysPrimary);
    }
}
