//! Canonical registry of `mires-link` environment switches and truthiness parsing.
//!
//! Every linker environment knob is declared once in [`EnvKnob`] so `cargo-mires` link
//! fingerprinting, `mires-link` daemon forwarding/stickiness checks, and partition cache
//! keys/bypasses cannot drift out of sync.

use std::fmt;

/// Lifetime scope of an environment variable inside `mires-link`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum EnvScope {
    /// Read fresh on every link invocation; safe to swap per request in `mires-link --daemon`.
    PerLink,
    /// Cached in a process-wide `OnceLock` (or process-lifetime thread pool); daemon requests
    /// whose value differs from the daemon's startup environment must fail closed to a local link.
    ProcessSticky,
}

/// Partition/ThinLTO disk-cache interaction for a codegen-affecting knob.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum CacheRule {
    /// Mix the resolved knob value into partition and ThinLTO cache keys.
    InKey,
    /// Bypass the partition/ThinLTO disk cache whenever enabled (fault injection, verification,
    /// or strict self-check modes).
    BypassDiskCache,
}

/// Behavioral category of a linker environment switch.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum EnvEffect {
    /// Alters emitted JS, optimization/planning decisions, or link-time verification outcomes.
    /// Always included in `cargo-mires`'s link fingerprint (`mires_link_fp`).
    Codegen(CacheRule),
    /// Controls cache storage location, cache enablement, or worker-thread parallelism without
    /// altering codegen semantics. Never invalidates `mires_link_fp`.
    CachePolicy,
    /// Logging, tracing, diagnostic formatting, or reporting only. Never invalidates
    /// `mires_link_fp`.
    DiagnosticsOnly,
}

/// Canonical enumeration of every `mires-link` environment switch.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum EnvKnob {
    // --- Codegen: cache-keyed ---
    /// `MIRES_JIR_PASSES`: whitelist of JIR SSA passes (`opt/pass_config.rs`).
    JirPasses,
    /// `MIRES_DISABLE_PASSES`: disable list of link/lowering pass groups (`opt/pass_config.rs`).
    DisablePasses,
    /// `MIRES_THIN_LTO`: force ThinLTO on or off (`link.rs`).
    ThinLto,
    /// `MIRES_STR_PROVENANCE`: string provenance policy `auto|fat|off` (`analysis/str_provenance`).
    StrProvenance,
    /// `MIRES_FAT_STR_REGION`: toggle fat-string region partitioning (`analysis/str_provenance/region.rs`).
    FatStrRegion,
    /// `MIRES_WORLD2_RAW`: override World-2 raw-pointer heap mode (`analysis/heap/mod.rs`).
    World2Raw,
    /// `MIRES_UTF16_STR`: kill-switch for UTF-16 string view optimization (`analysis/utf16_str.rs`).
    Utf16Str,
    /// `MIRES_HOST_STR`: kill-switch for `HostUtf16` string region planning (`analysis/host_str_region.rs`).
    HostStr,
    /// `MIRES_NATIVE_RC`: kill-switch for GC-native `Rc`/`Arc`/`Weak` lowering (`analysis/heap/native_rc.rs`).
    NativeRc,
    /// `MIRES_FAST_DEV`: kill-switch for direct JIR-S fast-dev lowering (`lower/fast_dev/mod.rs`, `link/compile/baseline_adapter.rs`).
    FastDev,
    /// `MIRES_NATIVE_VEC`: kill-switch for `NativeVec` representation (`analysis/heap/mod.rs`, `analysis/heap/partition_facts/solve.rs`).
    NativeVec,
    /// `MIRES_NATIVE_STRING`: kill-switch for `NativeString` representation (`analysis/heap/mod.rs`, `analysis/heap/partition_facts/solve.rs`).
    NativeString,
    /// `MIRES_UNBOXED_BOX`: kill-switch for `UnboxedBox` representation (`analysis/heap/mod.rs`, `analysis/heap/partition_facts/solve.rs`).
    UnboxedBox,
    /// `MIRES_DISABLE_RC_CELL`: disable `Rc`/`Cell` representation planning (`plan/rc_cell.rs`).
    DisableRcCell,
    /// `MIRES_WITNESS_CHECK`: force optimizer/ptr-world witness verification (`opt/witness.rs`, `analysis/ptr_world`).
    WitnessCheck,

    // --- Codegen / verification: disk-cache-bypassing ---
    /// `MIRES_BISECT`: per-function pass bisection filter and trace (`opt/bisect.rs`).
    Bisect,
    /// `MIRES_EMI_SEED`: deterministic IR-level EMI mutation seed and options (`opt/emi.rs`).
    EmiSeed,
    /// `MIRES_DYNAMIC_WITNESS`: emit dynamic runtime shadow witness checks (`opt/dynamic_witness.rs`).
    DynamicWitness,
    /// `MIRES_WITNESS_STRICT`: fail link on any witness failure (`opt/witness.rs`, overridable per link via `StrictZeroFailuresGuard`).
    WitnessStrict,
    /// `MIRES_ASSERT_ZERO_WITNESS_FAILURES`: legacy alias for `MIRES_WITNESS_STRICT` (`opt/witness.rs`).
    AssertZeroWitnessFailures,
    /// `MIRES_WITNESS_FAULT`: inject synthetic witness rollback faults (`opt/witness.rs`).
    WitnessFault,
    /// `MIRES_JIR_ABI_FAULT`: inject lowering decline to test retry path (`link/compile/driver.rs`).
    JirAbiFault,
    /// `MIRES_JIR_SELFCHECK`: emit decoded-body self-check verification (`link.rs`).
    JirSelfcheck,

    // --- Cache / execution policy ---
    /// `MIRES_CACHE_DIR`: persistent linker partition cache directory (`link/partition/mod.rs`).
    CacheDir,
    /// `MIRES_CACHE_DISABLE`: disable persistent linker partition cache (`link/partition/mod.rs`).
    CacheDisable,
    /// `MIRES_THREADS`: worker thread count (`par.rs`).
    Threads,

    // --- Diagnostics / reports / tracing ---
    /// `MIRES_COST_PROFILE`: print phase timing/counter profile (`profile.rs`).
    CostProfile,
    /// `MIRES_DIAG_FORMAT`: diagnostic wire format `plain|json` (`diag.rs`).
    DiagFormat,
    /// `MIRES_SUMMARY_REPORT`: print effects-summary coverage report (`link/compile/driver.rs`).
    SummaryReport,
    /// `MIRES_REACT_REPORT`: print or embed React optimization report (`link.rs`).
    ReactReport,
    /// `MIRES_OPT_DEBUG_FUNC`: dump optimizer IR for matching functions (`link/compile/driver.rs`).
    OptDebugFunc,
    /// `MIRES_O_DEBUG_FUNC`: dump Phase-O / inliner decisions for matching functions (`opt/inline/cost.rs`, `link/compile/o_group.rs`).
    ODebugFunc,
    /// `MIRES_REPR_DEBUG_SOLVE`: trace representation solver decisions (`link/compile/driver.rs`).
    ReprDebugSolve,
    /// `MIRES_REPR_DEBUG`: trace native type representation disqualifications (`plan/native_types.rs`).
    ReprDebug,
    /// `MIRES_EXPLAIN_REPR`: print representation summary explanations (`plan/soa_vec/mod.rs`, `plan/rc_cell.rs`, `driver.rs`, `thin_lto/stage1.rs`).
    ExplainRepr,
    /// `MIRES_HEAP_DEBUG`: trace heap isolation and boxing analysis (`analysis/heap/mod.rs`).
    HeapDebug,
    /// `MIRES_BV_DEBUG`: trace byte-view analysis (`analysis/byte_views/mod.rs`).
    BvDebug,
    /// `MIRES_POD_FLAT_DEBUG`: trace POD field flattening (`plan/pod_flat.rs`).
    PodFlatDebug,
    /// `MIRES_SOA_DEBUG`: trace Structure-of-Arrays `Vec` planning (`plan/soa_vec/mod.rs`).
    SoaDebug,
    /// `MIRES_FLAT_I64_ARRAY_DEBUG`: trace flat `i64`/`u64` array planning (`plan/flat_i64_array.rs`).
    FlatI64ArrayDebug,
    /// `MIRES_TYPEID_DEBUG`: trace `TypeId` constant folding (`opt/type_id_fold.rs`).
    TypeIdDebug,
    /// `MIRES_STR_PROV_DEBUG`: trace string provenance analysis (`analysis/str_provenance/mod.rs`, `link/partition/probe.rs`, `thin_lto/stage1.rs`).
    StrProvDebug,
    /// `MIRES_UTF16_STR_DEBUG`: trace UTF-16 string view analysis (`analysis/utf16_str.rs`).
    Utf16StrDebug,
    /// `MIRES_HOST_STR_DEBUG`: trace `HostUtf16` string region planning (`analysis/host_str_region.rs`).
    HostStrDebug,
    /// `MIRES_NATIVE_RC_DEBUG`: trace GC-native `Rc`/`Arc`/`Weak` disqualifications (`analysis/heap/native_rc.rs`).
    NativeRcDebug,
    /// `MIRES_THIN_LTO_DEBUG`: trace ThinLTO partition cache hits/misses (`link/thin_lto/stage2.rs`).
    ThinLtoDebug,
}

impl EnvKnob {
    /// Every linker environment knob in deterministic declaration order.
    pub const ALL: &'static [Self] = &[
        // Codegen: cache-keyed
        Self::JirPasses,
        Self::DisablePasses,
        Self::ThinLto,
        Self::StrProvenance,
        Self::FatStrRegion,
        Self::World2Raw,
        Self::Utf16Str,
        Self::HostStr,
        Self::NativeRc,
        Self::FastDev,
        Self::NativeVec,
        Self::NativeString,
        Self::UnboxedBox,
        Self::DisableRcCell,
        Self::WitnessCheck,
        // Codegen / verification: disk-cache-bypassing
        Self::Bisect,
        Self::EmiSeed,
        Self::DynamicWitness,
        Self::WitnessStrict,
        Self::AssertZeroWitnessFailures,
        Self::WitnessFault,
        Self::JirAbiFault,
        Self::JirSelfcheck,
        // Cache / execution policy
        Self::CacheDir,
        Self::CacheDisable,
        Self::Threads,
        // Diagnostics / reports / tracing
        Self::CostProfile,
        Self::DiagFormat,
        Self::SummaryReport,
        Self::ReactReport,
        Self::OptDebugFunc,
        Self::ODebugFunc,
        Self::ReprDebugSolve,
        Self::ReprDebug,
        Self::ExplainRepr,
        Self::HeapDebug,
        Self::BvDebug,
        Self::PodFlatDebug,
        Self::SoaDebug,
        Self::FlatI64ArrayDebug,
        Self::TypeIdDebug,
        Self::StrProvDebug,
        Self::Utf16StrDebug,
        Self::HostStrDebug,
        Self::NativeRcDebug,
        Self::ThinLtoDebug,
    ];

    /// Exact environment variable name (e.g. `"MIRES_THIN_LTO"`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::JirPasses => "MIRES_JIR_PASSES",
            Self::DisablePasses => "MIRES_DISABLE_PASSES",
            Self::ThinLto => "MIRES_THIN_LTO",
            Self::StrProvenance => "MIRES_STR_PROVENANCE",
            Self::FatStrRegion => "MIRES_FAT_STR_REGION",
            Self::World2Raw => "MIRES_WORLD2_RAW",
            Self::Utf16Str => "MIRES_UTF16_STR",
            Self::HostStr => "MIRES_HOST_STR",
            Self::NativeRc => "MIRES_NATIVE_RC",
            Self::FastDev => "MIRES_FAST_DEV",
            Self::NativeVec => "MIRES_NATIVE_VEC",
            Self::NativeString => "MIRES_NATIVE_STRING",
            Self::UnboxedBox => "MIRES_UNBOXED_BOX",
            Self::DisableRcCell => "MIRES_DISABLE_RC_CELL",
            Self::Bisect => "MIRES_BISECT",
            Self::EmiSeed => "MIRES_EMI_SEED",
            Self::DynamicWitness => "MIRES_DYNAMIC_WITNESS",
            Self::WitnessCheck => "MIRES_WITNESS_CHECK",
            Self::WitnessStrict => "MIRES_WITNESS_STRICT",
            Self::AssertZeroWitnessFailures => "MIRES_ASSERT_ZERO_WITNESS_FAILURES",
            Self::WitnessFault => "MIRES_WITNESS_FAULT",
            Self::JirAbiFault => "MIRES_JIR_ABI_FAULT",
            Self::JirSelfcheck => "MIRES_JIR_SELFCHECK",
            Self::CacheDir => "MIRES_CACHE_DIR",
            Self::CacheDisable => "MIRES_CACHE_DISABLE",
            Self::Threads => "MIRES_THREADS",
            Self::CostProfile => "MIRES_COST_PROFILE",
            Self::DiagFormat => "MIRES_DIAG_FORMAT",
            Self::SummaryReport => "MIRES_SUMMARY_REPORT",
            Self::ReactReport => "MIRES_REACT_REPORT",
            Self::OptDebugFunc => "MIRES_OPT_DEBUG_FUNC",
            Self::ODebugFunc => "MIRES_O_DEBUG_FUNC",
            Self::ReprDebugSolve => "MIRES_REPR_DEBUG_SOLVE",
            Self::ReprDebug => "MIRES_REPR_DEBUG",
            Self::ExplainRepr => "MIRES_EXPLAIN_REPR",
            Self::HeapDebug => "MIRES_HEAP_DEBUG",
            Self::BvDebug => "MIRES_BV_DEBUG",
            Self::PodFlatDebug => "MIRES_POD_FLAT_DEBUG",
            Self::SoaDebug => "MIRES_SOA_DEBUG",
            Self::FlatI64ArrayDebug => "MIRES_FLAT_I64_ARRAY_DEBUG",
            Self::TypeIdDebug => "MIRES_TYPEID_DEBUG",
            Self::StrProvDebug => "MIRES_STR_PROV_DEBUG",
            Self::Utf16StrDebug => "MIRES_UTF16_STR_DEBUG",
            Self::HostStrDebug => "MIRES_HOST_STR_DEBUG",
            Self::NativeRcDebug => "MIRES_NATIVE_RC_DEBUG",
            Self::ThinLtoDebug => "MIRES_THIN_LTO_DEBUG",
        }
    }

    /// Look up an [`EnvKnob`] by its exact environment variable name.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|knob| knob.name() == name)
    }

    /// Whether `mires-link` reads this knob fresh per link or freezes it in a process-wide
    /// `OnceLock`.
    ///
    /// `WitnessStrict` and `AssertZeroWitnessFailures` are [`EnvScope::PerLink`] because the
    /// daemon overrides them per request via `StrictZeroFailuresGuard`.
    #[must_use]
    pub const fn scope(self) -> EnvScope {
        match self {
            Self::ThinLto
            | Self::StrProvenance
            | Self::FatStrRegion
            | Self::World2Raw
            | Self::Utf16Str
            | Self::HostStr
            | Self::NativeRc
            | Self::FastDev
            | Self::NativeVec
            | Self::NativeString
            | Self::UnboxedBox
            | Self::WitnessStrict
            | Self::AssertZeroWitnessFailures
            | Self::JirAbiFault
            | Self::JirSelfcheck
            | Self::CacheDir
            | Self::CacheDisable
            | Self::CostProfile
            | Self::DiagFormat
            | Self::SummaryReport
            | Self::ReactReport
            | Self::ODebugFunc
            | Self::ExplainRepr
            | Self::TypeIdDebug
            | Self::StrProvDebug
            | Self::Utf16StrDebug
            | Self::HostStrDebug
            | Self::NativeRcDebug
            | Self::ThinLtoDebug => EnvScope::PerLink,

            Self::JirPasses
            | Self::DisablePasses
            | Self::DisableRcCell
            | Self::Bisect
            | Self::EmiSeed
            | Self::DynamicWitness
            | Self::WitnessCheck
            | Self::WitnessFault
            | Self::Threads
            | Self::OptDebugFunc
            | Self::ReprDebugSolve
            | Self::ReprDebug
            | Self::HeapDebug
            | Self::BvDebug
            | Self::PodFlatDebug
            | Self::SoaDebug
            | Self::FlatI64ArrayDebug => EnvScope::ProcessSticky,
        }
    }

    /// Behavioral effect of this knob on codegen, caching, and diagnostics.
    #[must_use]
    pub const fn effect(self) -> EnvEffect {
        match self {
            Self::JirPasses
            | Self::DisablePasses
            | Self::ThinLto
            | Self::StrProvenance
            | Self::FatStrRegion
            | Self::World2Raw
            | Self::Utf16Str
            | Self::HostStr
            | Self::NativeRc
            | Self::FastDev
            | Self::NativeVec
            | Self::NativeString
            | Self::UnboxedBox
            | Self::DisableRcCell
            | Self::WitnessCheck => EnvEffect::Codegen(CacheRule::InKey),

            Self::Bisect
            | Self::EmiSeed
            | Self::DynamicWitness
            | Self::WitnessStrict
            | Self::AssertZeroWitnessFailures
            | Self::WitnessFault
            | Self::JirAbiFault
            | Self::JirSelfcheck => EnvEffect::Codegen(CacheRule::BypassDiskCache),

            Self::CacheDir | Self::CacheDisable | Self::Threads => EnvEffect::CachePolicy,

            Self::CostProfile
            | Self::DiagFormat
            | Self::SummaryReport
            | Self::ReactReport
            | Self::OptDebugFunc
            | Self::ODebugFunc
            | Self::ReprDebugSolve
            | Self::ReprDebug
            | Self::ExplainRepr
            | Self::HeapDebug
            | Self::BvDebug
            | Self::PodFlatDebug
            | Self::SoaDebug
            | Self::FlatI64ArrayDebug
            | Self::TypeIdDebug
            | Self::StrProvDebug
            | Self::Utf16StrDebug
            | Self::HostStrDebug
            | Self::NativeRcDebug
            | Self::ThinLtoDebug => EnvEffect::DiagnosticsOnly,
        }
    }

    /// Whether changing this knob must invalidate `cargo-mires`'s link fingerprint (`mires_link_fp`).
    #[must_use]
    pub const fn affects_link_fingerprint(self) -> bool {
        matches!(self.effect(), EnvEffect::Codegen(_))
    }

    /// Whether this knob's resolved value must be hashed into partition/ThinLTO cache keys.
    #[must_use]
    pub const fn in_cache_key(self) -> bool {
        matches!(self.effect(), EnvEffect::Codegen(CacheRule::InKey))
    }

    /// Whether enabling this knob must bypass the partition/ThinLTO disk cache so verification,
    /// fault injection, or diagnostic/report hooks actually execute.
    #[must_use]
    pub const fn bypasses_disk_cache(self) -> bool {
        matches!(
            self.effect(),
            EnvEffect::Codegen(CacheRule::BypassDiskCache)
        ) || matches!(
            self,
            Self::OptDebugFunc | Self::SummaryReport | Self::ReactReport
        )
    }

    /// Whether enabling this knob emits ad-hoc `eprintln!` trace output directly to process stderr
    /// across internal compiler modules.
    ///
    /// Persistent `mires-link --daemon` requests carrying any of these knobs fail closed with
    /// `FallbackRequired` so the client runs locally with inherited stderr instead of losing trace
    /// output to the detached daemon's `/dev/null`.
    #[must_use]
    pub const fn writes_unbuffered_stderr(self) -> bool {
        match self {
            Self::Bisect
            | Self::EmiSeed
            | Self::SummaryReport
            | Self::OptDebugFunc
            | Self::ODebugFunc
            | Self::ReprDebugSolve
            | Self::ReprDebug
            | Self::ExplainRepr
            | Self::HeapDebug
            | Self::BvDebug
            | Self::PodFlatDebug
            | Self::SoaDebug
            | Self::FlatI64ArrayDebug
            | Self::TypeIdDebug
            | Self::StrProvDebug
            | Self::Utf16StrDebug
            | Self::HostStrDebug
            | Self::NativeRcDebug
            | Self::ThinLtoDebug => true,

            // Captured in `DaemonResponse::LinkResult.stderr` (`Sink` diagnostics, witness summary,
            // React report, JIR selfcheck, cost profile) or does not print to stderr.
            Self::JirPasses
            | Self::DisablePasses
            | Self::ThinLto
            | Self::StrProvenance
            | Self::FatStrRegion
            | Self::World2Raw
            | Self::Utf16Str
            | Self::HostStr
            | Self::NativeRc
            | Self::FastDev
            | Self::NativeVec
            | Self::NativeString
            | Self::UnboxedBox
            | Self::DisableRcCell
            | Self::WitnessCheck
            | Self::DynamicWitness
            | Self::WitnessStrict
            | Self::AssertZeroWitnessFailures
            | Self::WitnessFault
            | Self::JirAbiFault
            | Self::JirSelfcheck
            | Self::CacheDir
            | Self::CacheDisable
            | Self::Threads
            | Self::CostProfile
            | Self::DiagFormat
            | Self::ReactReport => false,
        }
    }
}

impl fmt::Display for EnvKnob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Canonical boolean truthiness parser for Mires environment variables.
///
/// Trims surrounding ASCII whitespace and matches case-insensitively:
/// - `"1"`, `"true"`, `"on"`, `"yes"` -> `Some(true)`
/// - `"0"`, `"false"`, `"off"`, `"no"` -> `Some(false)`
/// - empty or unrecognized strings -> `None`
#[must_use]
pub fn parse_env_bool(raw: &str) -> Option<bool> {
    let trimmed = raw.trim();
    if trimmed == "1"
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("on")
        || trimmed.eq_ignore_ascii_case("yes")
    {
        Some(true)
    } else if trimmed == "0"
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("no")
    {
        Some(false)
    } else {
        None
    }
}

/// Canonical tristate parser for optional Mires environment variables (`None` when unset or
/// unrecognized, `Some(true)` for truthy, `Some(false)` for falsy).
#[must_use]
pub fn parse_env_tristate(raw: Option<&str>) -> Option<bool> {
    raw.and_then(parse_env_bool)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn env_knob_registry_is_unique_complete_and_round_trips() {
        let mut names = BTreeSet::new();
        let mut variants = BTreeSet::new();
        for &knob in EnvKnob::ALL {
            let name = knob.name();
            assert!(
                name.starts_with("MIRES_"),
                "expected MIRES_ prefix on {knob:?} -> `{name}`"
            );
            assert!(
                names.insert(name),
                "duplicate env var name `{name}` in EnvKnob::ALL"
            );
            assert!(
                variants.insert(knob),
                "duplicate variant `{knob:?}` in EnvKnob::ALL"
            );
            assert_eq!(EnvKnob::parse(name), Some(knob));
            assert_eq!(knob.to_string(), name);
        }
        assert_eq!(EnvKnob::parse("MIRES_NONEXISTENT_KNOB"), None);
    }

    #[test]
    fn fingerprint_and_cache_rules_cover_all_codegen_knobs_and_exclude_cache_policy() {
        // All codegen-affecting knobs (including the 6 previously missing from LINK_ENV_VARS)
        // must invalidate `mires_link_fp`.
        for knob in [
            EnvKnob::JirPasses,
            EnvKnob::DisablePasses,
            EnvKnob::ThinLto,
            EnvKnob::StrProvenance,
            EnvKnob::FatStrRegion,
            EnvKnob::World2Raw,
            EnvKnob::Utf16Str,
            EnvKnob::HostStr,
            EnvKnob::NativeRc,
            EnvKnob::FastDev,
            EnvKnob::NativeVec,
            EnvKnob::NativeString,
            EnvKnob::UnboxedBox,
            EnvKnob::DisableRcCell,
            EnvKnob::Bisect,
            EnvKnob::EmiSeed,
            EnvKnob::DynamicWitness,
            EnvKnob::WitnessCheck,
            EnvKnob::WitnessStrict,
            EnvKnob::AssertZeroWitnessFailures,
            EnvKnob::WitnessFault,
            EnvKnob::JirAbiFault,
            EnvKnob::JirSelfcheck,
        ] {
            assert!(
                knob.affects_link_fingerprint(),
                "{knob} must affect link fingerprint"
            );
        }

        // Cache policy and diagnostic switches must never invalidate `mires_link_fp`.
        for knob in [
            EnvKnob::CacheDir,
            EnvKnob::CacheDisable,
            EnvKnob::Threads,
            EnvKnob::CostProfile,
            EnvKnob::DiagFormat,
            EnvKnob::SummaryReport,
            EnvKnob::ReactReport,
            EnvKnob::OptDebugFunc,
            EnvKnob::ODebugFunc,
            EnvKnob::ReprDebugSolve,
            EnvKnob::ReprDebug,
            EnvKnob::ExplainRepr,
            EnvKnob::HeapDebug,
            EnvKnob::BvDebug,
            EnvKnob::PodFlatDebug,
            EnvKnob::SoaDebug,
            EnvKnob::FlatI64ArrayDebug,
            EnvKnob::TypeIdDebug,
            EnvKnob::StrProvDebug,
            EnvKnob::Utf16StrDebug,
            EnvKnob::HostStrDebug,
            EnvKnob::NativeRcDebug,
            EnvKnob::ThinLtoDebug,
        ] {
            assert!(
                !knob.affects_link_fingerprint(),
                "{knob} must NOT affect link fingerprint"
            );
        }

        // Diagnostic knobs whose OnceLocks were removed are read per link.
        assert_eq!(EnvKnob::CostProfile.scope(), EnvScope::PerLink);
        assert_eq!(EnvKnob::ODebugFunc.scope(), EnvScope::PerLink);
        assert_eq!(EnvKnob::StrProvDebug.scope(), EnvScope::PerLink);
        assert_eq!(EnvKnob::ExplainRepr.scope(), EnvScope::PerLink);

        // Disk cache bypass checks.
        // `WitnessCheck` is cache-keyed (`InKey`) rather than bypassed: partitions persist
        // `witnesses_recorded` and reject `witnesses_failed > 0`, so keying separates
        // witness-checked entries from unchecked entries while preserving warm ThinLTO cache
        // hits under `MIRES_WITNESS_CHECK=1`. `WitnessStrict`, `WitnessFault`, and
        // `DynamicWitness` still force full bypass.
        for knob in [
            EnvKnob::Bisect,
            EnvKnob::EmiSeed,
            EnvKnob::DynamicWitness,
            EnvKnob::WitnessStrict,
            EnvKnob::AssertZeroWitnessFailures,
            EnvKnob::WitnessFault,
            EnvKnob::JirAbiFault,
            EnvKnob::JirSelfcheck,
            EnvKnob::OptDebugFunc,
            EnvKnob::SummaryReport,
            EnvKnob::ReactReport,
        ] {
            assert!(knob.bypasses_disk_cache(), "{knob} must bypass disk cache");
        }
        assert_eq!(EnvKnob::Bisect.scope(), EnvScope::ProcessSticky);
        assert!(EnvKnob::Bisect.writes_unbuffered_stderr());
        assert_eq!(EnvKnob::EmiSeed.scope(), EnvScope::ProcessSticky);
        assert!(EnvKnob::EmiSeed.writes_unbuffered_stderr());
        for knob in [
            EnvKnob::FastDev,
            EnvKnob::NativeVec,
            EnvKnob::NativeString,
            EnvKnob::UnboxedBox,
        ] {
            assert_eq!(knob.scope(), EnvScope::PerLink);
            assert!(knob.in_cache_key());
            assert!(!knob.bypasses_disk_cache());
            assert!(!knob.writes_unbuffered_stderr());
        }
        assert!(EnvKnob::WitnessCheck.in_cache_key());
        assert!(!EnvKnob::WitnessCheck.bypasses_disk_cache());
        assert!(EnvKnob::ThinLto.in_cache_key());
        assert!(!EnvKnob::ThinLto.bypasses_disk_cache());
    }

    #[test]
    fn parse_env_bool_and_tristate_handle_truthy_falsy_and_unknown_inputs() {
        for truthy in [
            "1", "true", "TRUE", "True", "on", "ON", "yes", "YES", " 1 ", "\tTrue\n",
        ] {
            assert_eq!(parse_env_bool(truthy), Some(true), "raw={truthy:?}");
            assert_eq!(
                parse_env_tristate(Some(truthy)),
                Some(true),
                "raw={truthy:?}"
            );
        }
        for falsy in [
            "0", "false", "FALSE", "False", "off", "OFF", "no", "NO", " 0 ", " off\n",
        ] {
            assert_eq!(parse_env_bool(falsy), Some(false), "raw={falsy:?}");
            assert_eq!(
                parse_env_tristate(Some(falsy)),
                Some(false),
                "raw={falsy:?}"
            );
        }
        for unknown in ["", "   ", "2", "maybe", "auto", "fat", "table", "y", "n"] {
            assert_eq!(parse_env_bool(unknown), None, "raw={unknown:?}");
            assert_eq!(parse_env_tristate(Some(unknown)), None, "raw={unknown:?}");
        }
        assert_eq!(parse_env_tristate(None), None);
    }
}
