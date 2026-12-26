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

/// Reads the raw `MIRES_RSC_SPLIT` environment variable, if set.
#[must_use]
pub(crate) fn read_rsc_split_raw() -> Option<String> {
    read_raw(ENV_RSC_SPLIT)
}

/// Returns `true` when `MIRES_RSC_SPLIT` is set to a truthy value (`"1"`, `"true"`, `"on"`, `"yes"`).
#[must_use]
pub(crate) fn rsc_split_enabled() -> bool {
    read_raw(ENV_RSC_SPLIT).is_some_and(|raw| parse_env_bool(&raw) == Some(true))
}

/// Reads the raw `MIRES_RSC_CLIENT_SPECIFIERS` environment variable, if set.
#[must_use]
pub(crate) fn read_rsc_client_specifiers_raw() -> Option<String> {
    read_raw(ENV_RSC_CLIENT_SPECIFIERS)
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

/// Reads `MIRES_RSC_CLIENT_SPECIFIERS` from the current environment.
#[must_use]
pub(crate) fn rsc_client_specifiers() -> std::collections::BTreeSet<String> {
    read_rsc_client_specifiers_raw()
        .as_deref()
        .map(parse_rsc_client_specifiers)
        .unwrap_or_default()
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
}
