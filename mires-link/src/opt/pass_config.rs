//! Environment overrides can change generated code even when the command line
//! is identical. Include the effective masks in partition cache keys.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use mires_object::jir::hash::Hasher128;

use crate::opts::{OptimizerPass, OptimizerPassMask, Opts, Profile};

/// Canonical JIR optimizer pass identifier unifying `MIRES_JIR_PASSES` selection, interprocedural
/// Phase O toggles, and step verification diagnostics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum JirPass {
    Constprop = 0,
    Pea = 1,
    Dce = 2,
    SliceIter = 3,
    Range = 4,
    Inline = 5,
    Devirt = 6,
    HostArgs = 7,
    SliceForward = 8,
    Gvn = 9,
    InlineProbe = 10,
    Licm = 11,
    BceHoist = 12,
    LoopUnroll = 13,
    MemoSlots = 14,
    DynamicWitness = 15,
}

impl JirPass {
    /// Passes selectable by `MIRES_JIR_PASSES`.
    pub const ENV_SELECTABLE: [Self; 8] = [
        Self::Constprop,
        Self::Pea,
        Self::Dce,
        Self::SliceIter,
        Self::Range,
        Self::Inline,
        Self::Devirt,
        Self::HostArgs,
    ];

    const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    const fn env_name(self) -> Option<&'static str> {
        match self {
            Self::Constprop => Some("constprop"),
            Self::Pea => Some("pea"),
            Self::Dce => Some("dce"),
            Self::SliceIter => Some("slice-iter"),
            Self::Range => Some("range"),
            Self::Inline => Some("inline"),
            Self::Devirt => Some("devirt"),
            Self::HostArgs => Some("host-args"),
            Self::SliceForward
            | Self::Gvn
            | Self::InlineProbe
            | Self::Licm
            | Self::BceHoist
            | Self::LoopUnroll
            | Self::MemoSlots
            | Self::DynamicWitness => None,
        }
    }

    pub(crate) const fn step_name(self) -> &'static str {
        match self {
            Self::Constprop => "constprop",
            Self::Pea => "sroa",
            Self::Dce => "ast-dce",
            Self::SliceIter => "slice-iterator-cursor",
            Self::Range => "range",
            Self::Inline => "inline",
            Self::Devirt => "devirt",
            Self::HostArgs => "host-arguments",
            Self::SliceForward => "slice-forward",
            Self::Gvn => "gvn",
            Self::InlineProbe => "inline-probe",
            Self::Licm => "licm",
            Self::BceHoist => "bce-hoist",
            Self::LoopUnroll => "loop-unroll",
            Self::MemoSlots => "memo-slots",
            Self::DynamicWitness => "dynamic-witness",
        }
    }
}

/// Bitset of [`JirPass`] toggles parsed once from `MIRES_JIR_PASSES`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct JirPassMask(u16);

impl JirPassMask {
    pub const ALL: Self = {
        let mut bits = 0u16;
        let mut i = 0;
        while i < JirPass::ENV_SELECTABLE.len() {
            bits |= JirPass::ENV_SELECTABLE[i].bit();
            i += 1;
        }
        Self(bits)
    };

    #[inline]
    pub const fn contains(self, pass: JirPass) -> bool {
        (self.0 & pass.bit()) != 0
    }

    #[must_use]
    pub fn parse(names: &str) -> Self {
        let mut bits = 0u16;
        for part in names.split(',').map(str::trim) {
            for pass in JirPass::ENV_SELECTABLE {
                if pass.env_name() == Some(part) {
                    bits |= pass.bit();
                }
            }
        }
        Self(bits)
    }

    /// Reads `MIRES_JIR_PASSES` once per process.
    pub fn from_env() -> Self {
        static MASK: OnceLock<JirPassMask> = OnceLock::new();
        *MASK.get_or_init(
            || match crate::env::read_knob(crate::env::EnvKnob::JirPasses) {
                None => Self::ALL,
                Some(names) => Self::parse(&names),
            },
        )
    }

    #[inline]
    pub(crate) const fn raw_bits(self) -> u16 {
        self.0
    }
}

/// The eleven link-time JS-AST / representation optimization groups toggleable via
/// `MIRES_DISABLE_PASSES` (comma/whitespace-separated).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(u8)]
pub enum PassGroup {
    LoopOpt = 0,
    PostOpt = 1,
    Sroa = 2,
    FnOpt = 3,
    EnumRepr = 4,
    SoaVec = 5,
    PodFlat = 6,
    I64Pair = 7,
    BstrOpt = 8,
    HoistConsts = 9,
    AbiFlat = 10,
}

impl PassGroup {
    /// Every canonical [`PassGroup`] in declaration order.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "canonical declaration list exercised by PassGroup parser tests"
        )
    )]
    pub const ALL: &'static [Self] = &[
        Self::LoopOpt,
        Self::PostOpt,
        Self::Sroa,
        Self::FnOpt,
        Self::EnumRepr,
        Self::SoaVec,
        Self::PodFlat,
        Self::I64Pair,
        Self::BstrOpt,
        Self::HoistConsts,
        Self::AbiFlat,
    ];

    const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    /// Canonical snake_case identifier accepted by `MIRES_DISABLE_PASSES`.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "canonical snake_case spelling exercised by PassGroup parser tests"
        )
    )]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LoopOpt => "loop_opt",
            Self::PostOpt => "post_opt",
            Self::Sroa => "sroa",
            Self::FnOpt => "fn_opt",
            Self::EnumRepr => "enum_repr",
            Self::SoaVec => "soa_vec",
            Self::PodFlat => "pod_flat",
            Self::I64Pair => "i64_pair",
            Self::BstrOpt => "bstr_opt",
            Self::HoistConsts => "hoist_consts",
            Self::AbiFlat => "abi_flat",
        }
    }

    /// Parses one raw or normalized `MIRES_DISABLE_PASSES` token (case-insensitive, `-` or `_`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
        Some(match norm.as_str() {
            "loop_opt" => Self::LoopOpt,
            "post_opt" => Self::PostOpt,
            "sroa" => Self::Sroa,
            "fn_opt" => Self::FnOpt,
            "enum_repr" => Self::EnumRepr,
            "soa_vec" => Self::SoaVec,
            "pod_flat" => Self::PodFlat,
            "i64_pair" => Self::I64Pair,
            "bstr_opt" => Self::BstrOpt,
            "hoist_consts" => Self::HoistConsts,
            "abi_flat" => Self::AbiFlat,
            _ => return None,
        })
    }

    /// Parses a comma/whitespace-separated `MIRES_DISABLE_PASSES` string into typed [`PassGroup`]s.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "set helper exercised by PassGroup parser tests")
    )]
    #[must_use]
    pub fn parse_disabled_set(raw: &str) -> BTreeSet<Self> {
        raw.split(|c: char| c == ',' || c.is_ascii_whitespace())
            .filter_map(Self::parse)
            .collect()
    }
}

/// Bitset of disabled [`PassGroup`]s parsed once from `MIRES_DISABLE_PASSES`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PassGroupMask(u16);

impl PassGroupMask {
    pub const EMPTY: Self = Self(0);

    #[inline]
    pub const fn contains(self, group: PassGroup) -> bool {
        (self.0 & group.bit()) != 0
    }

    #[must_use]
    pub fn parse(raw: &str) -> Self {
        let mut bits = 0u16;
        for token in raw.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
            if let Some(group) = PassGroup::parse(token) {
                bits |= group.bit();
            }
        }
        Self(bits)
    }

    /// Reads `MIRES_DISABLE_PASSES` once per process.
    pub fn disabled_from_env() -> Self {
        static DISABLED: OnceLock<PassGroupMask> = OnceLock::new();
        *DISABLED.get_or_init(
            || match crate::env::read_knob(crate::env::EnvKnob::DisablePasses) {
                Some(raw) => Self::parse(&raw),
                None => Self::EMPTY,
            },
        )
    }

    #[inline]
    pub(crate) const fn raw_bits(self) -> u16 {
        self.0
    }
}

/// Policy controlling link-time identical-body function merging (`link_dedup`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LinkDedupMode {
    /// Disabled (`js-opt=off` or `OptimizerPass::LinkDedup` omitted from `optimizer_passes`).
    Off,
    /// Shape-safe deduplication (`Profile::ReleaseSpeed`): merges identical bodies only when
    /// they share exact Rust parameter/return shapes, are cold (diverging, non-loop drop glue,
    /// or cold-only callers), or contain no parameter/allocation/IC-sensitive operations,
    /// keeping hot distinct-HiddenClass property/element accesses monomorphic for V8 ICs.
    ShapeSafe,
    /// Full body-text deduplication (`Profile::ReleaseSize` and unprofiled `js-opt=on`).
    Full,
}

/// Optimization intensity tier derived from [`Opts`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OptTier {
    Unoptimized,
    Optimized,
    ReleaseSpeed,
}

/// Unified typed pass configuration for one link, combining [`Opts`] flags with process-level
/// `MIRES_JIR_PASSES` and `MIRES_DISABLE_PASSES` masks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PassConfig {
    opt_tier: OptTier,
    optimizer_passes: OptimizerPassMask,
    flat_abi_opt: bool,
    jir_passes: JirPassMask,
    disabled_groups: PassGroupMask,
}

impl PassConfig {
    /// Resolves the effective pass configuration from `opts` and the cached process environment.
    #[inline]
    #[must_use]
    pub fn from_opts(opts: &Opts) -> Self {
        Self::from_parts(
            opts,
            JirPassMask::from_env(),
            PassGroupMask::disabled_from_env(),
        )
    }

    /// Builds a [`PassConfig`] from explicit masks (deterministic for unit tests without mutating
    /// process environment variables).
    #[inline]
    #[must_use]
    pub const fn from_parts(
        opts: &Opts,
        jir_passes: JirPassMask,
        disabled_groups: PassGroupMask,
    ) -> Self {
        let opt_tier = if !opts.is_optimized() {
            OptTier::Unoptimized
        } else if matches!(opts.profile(), Some(Profile::ReleaseSpeed)) {
            OptTier::ReleaseSpeed
        } else {
            OptTier::Optimized
        };
        Self {
            opt_tier,
            optimizer_passes: opts.optimizer().pass_mask(),
            flat_abi_opt: opts.flat_abi(),
            jir_passes,
            disabled_groups,
        }
    }

    /// Whether global optimization (`js-opt=on`) is active.
    #[inline]
    #[must_use]
    pub const fn is_optimized(self) -> bool {
        !matches!(self.opt_tier, OptTier::Unoptimized)
    }

    #[inline]
    const fn is_release_speed(self) -> bool {
        matches!(self.opt_tier, OptTier::ReleaseSpeed)
    }

    #[inline]
    const fn applies_opt(self, pass: OptimizerPass) -> bool {
        self.is_optimized() && self.optimizer_passes.contains(pass)
    }

    /// Whether `pass` is selected in the JIR pass mask (`MIRES_JIR_PASSES`).
    #[inline]
    #[must_use]
    pub const fn jir_pass(self, pass: JirPass) -> bool {
        self.jir_passes.contains(pass)
    }

    /// Whether `group` is enabled (not disabled via `MIRES_DISABLE_PASSES`).
    #[inline]
    #[must_use]
    pub const fn group_enabled(self, group: PassGroup) -> bool {
        !self.disabled_groups.contains(group)
    }

    /// Whether the interprocedural Phase O group (summaries, inlining, devirt, drop/invoke pruning)
    /// is enabled.
    #[inline]
    #[must_use]
    pub const fn o_group(self) -> bool {
        self.applies_opt(OptimizerPass::AstDce)
    }

    /// Whether Phase O inlining is enabled.
    #[inline]
    #[must_use]
    pub const fn inline(self) -> bool {
        self.o_group() && self.jir_pass(JirPass::Inline)
    }

    /// Whether Phase O devirtualization is enabled.
    #[inline]
    #[must_use]
    pub const fn devirt(self) -> bool {
        self.o_group() && self.jir_pass(JirPass::Devirt)
    }

    /// Whether Phase O / SSA dead-code elimination & invoke pruning is enabled.
    #[inline]
    #[must_use]
    pub const fn ssa_dce(self) -> bool {
        self.applies_opt(OptimizerPass::AstDce) && self.jir_pass(JirPass::Dce)
    }

    /// Whether SSA constant-value parameter merging is enabled.
    #[inline]
    #[must_use]
    pub const fn ssa_constprop(self) -> bool {
        self.jir_pass(JirPass::Constprop)
    }

    /// Whether SSA range / bounds-check elimination is enabled.
    #[inline]
    #[must_use]
    pub const fn ssa_range(self) -> bool {
        self.applies_opt(OptimizerPass::AstDce) && self.jir_pass(JirPass::Range)
    }

    /// Whether speed-profile loop versioning / BCE-hoist is enabled before SSA range analysis.
    #[inline]
    #[must_use]
    pub const fn ssa_bce_hoist(self) -> bool {
        self.is_release_speed() && self.ssa_range() && self.group_enabled(PassGroup::LoopOpt)
    }

    /// Whether speed-profile SSA loop unrolling is enabled after range analysis.
    #[inline]
    #[must_use]
    pub const fn ssa_loop_unroll(self) -> bool {
        self.is_release_speed() && self.ssa_dce() && self.group_enabled(PassGroup::LoopOpt)
    }

    /// Whether React memo-cache dead-slot compaction is enabled.
    #[inline]
    #[must_use]
    pub const fn ssa_memo_slots(self) -> bool {
        self.ast_dce()
    }

    /// Whether SSA partial escape analysis / scalarization is enabled.
    #[inline]
    #[must_use]
    pub const fn ssa_pea(self) -> bool {
        self.applies_opt(OptimizerPass::Sroa) && self.jir_pass(JirPass::Pea)
    }

    /// Whether SSA slice-iterator cursor lowering is enabled.
    #[inline]
    #[must_use]
    pub const fn ssa_slice_iter(self) -> bool {
        self.applies_opt(OptimizerPass::AstDce) && self.jir_pass(JirPass::SliceIter)
    }

    /// Whether SSA host-arguments lowering is enabled.
    #[inline]
    #[must_use]
    pub const fn ssa_host_args(self) -> bool {
        self.ssa_dce() && self.jir_pass(JirPass::HostArgs)
    }

    /// Whether SSA global value numbering (and paired LICM) is enabled.
    #[inline]
    #[must_use]
    pub const fn ssa_gvn(self) -> bool {
        self.ssa_dce()
    }

    /// Maximum fixpoint rounds of SSA partial escape analysis (`opt::partial_escape`).
    #[inline]
    #[must_use]
    pub const fn max_pea_rounds(self) -> usize {
        3
    }

    /// Whether byte-string ABI specialization (`plan::bstr_abi`) is enabled.
    #[inline]
    #[must_use]
    pub const fn bstr_abi(self) -> bool {
        self.flat_abi()
    }

    /// Whether interprocedural ASCII-provenance analysis (`analysis::ascii`) is enabled.
    #[inline]
    #[must_use]
    pub const fn ascii_analysis(self) -> bool {
        self.is_optimized()
    }

    /// Whether whole-program constant table compaction (`hoist_consts::tables::compact_const_tables`)
    /// is enabled.
    #[inline]
    #[must_use]
    pub const fn compact_const_tables(self) -> bool {
        self.hoist_consts()
    }

    /// Whether Phase O runs multiple outer/inner inlining rounds.
    #[inline]
    #[must_use]
    pub const fn multi_round_inline(self) -> bool {
        true
    }

    /// Whether JS-AST `post_opt` runs multi-round folding and follow-up SROA/post_opt passes.
    #[inline]
    #[must_use]
    pub const fn multi_round_post_opt(self) -> bool {
        true
    }

    /// Whether compile-time `RuntimeCheck` folding is enabled during SSA construction.
    #[inline]
    #[must_use]
    pub const fn fold_runtime_checks(self) -> bool {
        self.applies_opt(OptimizerPass::AstDce)
    }

    /// Whether whole-type native container representations (`plan::native_types`) are enabled.
    #[inline]
    #[must_use]
    pub const fn native_representations(self) -> bool {
        self.applies_opt(OptimizerPass::NativeRepresentations)
    }

    /// Policy for link-time duplicate function merging (`link_dedup`).
    #[inline]
    #[must_use]
    pub const fn link_dedup_mode(self) -> LinkDedupMode {
        if !self.applies_opt(OptimizerPass::LinkDedup) {
            LinkDedupMode::Off
        } else if self.is_release_speed() {
            LinkDedupMode::ShapeSafe
        } else {
            LinkDedupMode::Full
        }
    }

    /// Whether link-time duplicate function merging (`link_dedup`) is enabled.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub const fn link_dedup(self) -> bool {
        !matches!(self.link_dedup_mode(), LinkDedupMode::Off)
    }

    /// Whether flat direct-call ABI planning (`plan::abi_flat`) is enabled.
    #[inline]
    #[must_use]
    pub const fn flat_abi(self) -> bool {
        self.flat_abi_opt
            && self.applies_opt(OptimizerPass::Sroa)
            && self.group_enabled(PassGroup::AbiFlat)
    }

    /// Whether enum representation specialization (`plan::enum_repr`) is enabled.
    #[inline]
    #[must_use]
    pub const fn enum_repr(self) -> bool {
        self.is_optimized() && self.group_enabled(PassGroup::EnumRepr)
    }

    /// Whether POD field flattening (`plan::pod_flat`) is enabled.
    #[inline]
    #[must_use]
    pub const fn pod_flat(self) -> bool {
        self.is_optimized() && self.group_enabled(PassGroup::PodFlat)
    }

    /// Whether Structure-of-Arrays `Vec` lowering (`plan::soa_vec`) is enabled.
    #[inline]
    #[must_use]
    pub const fn soa_vec(self) -> bool {
        self.is_optimized() && self.group_enabled(PassGroup::SoaVec)
    }

    /// Whether module-level constant hoisting (`link::hoist_consts`) is enabled.
    #[inline]
    #[must_use]
    pub const fn hoist_consts(self) -> bool {
        self.is_optimized() && self.group_enabled(PassGroup::HoistConsts)
    }

    /// Whether byte-string / fat-region JS-AST optimizations are enabled.
    #[inline]
    #[must_use]
    pub const fn bstr_opt(self) -> bool {
        self.group_enabled(PassGroup::BstrOpt)
    }

    /// Whether finished-AST SROA (`mires-jsast/src/sroa`) is enabled.
    #[inline]
    #[must_use]
    pub const fn sroa_ast(self) -> bool {
        self.applies_opt(OptimizerPass::Sroa) && self.group_enabled(PassGroup::Sroa)
    }

    /// Whether JS-AST DCE/peephole post-passes are enabled.
    #[inline]
    #[must_use]
    pub const fn ast_dce(self) -> bool {
        self.applies_opt(OptimizerPass::AstDce)
    }

    /// Whether per-function JS-AST `fn_opt` passes are enabled.
    #[inline]
    #[must_use]
    pub const fn fn_opt(self) -> bool {
        self.group_enabled(PassGroup::FnOpt)
    }

    /// Whether per-function JS-AST `post_opt` passes are enabled.
    #[inline]
    #[must_use]
    pub const fn post_opt(self) -> bool {
        self.group_enabled(PassGroup::PostOpt)
    }

    /// Mixes the environment-sourced pass masks into a partition/ThinLTO cache key digest.
    pub fn hash_env_into(self, hasher: &mut Hasher128) {
        hasher.write(&self.disabled_groups.raw_bits().to_le_bytes());
        hasher.write(&self.jir_passes.raw_bits().to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opts::Profile;

    #[test]
    fn pass_config_unifies_opts_jir_and_group_masks() {
        let speed = Opts::for_profile(Profile::ReleaseSpeed);
        let cfg = PassConfig::from_parts(&speed, JirPassMask::ALL, PassGroupMask::EMPTY);
        assert!(cfg.is_optimized());
        assert!(cfg.o_group());
        assert!(cfg.inline());
        assert!(cfg.devirt());
        assert!(cfg.ssa_dce());
        assert!(cfg.ssa_pea());
        assert!(cfg.flat_abi());
        assert!(cfg.enum_repr());
        assert!(cfg.soa_vec());
        assert!(cfg.pod_flat());
        assert!(cfg.sroa_ast());
        assert!(cfg.link_dedup());
        assert_eq!(cfg.link_dedup_mode(), LinkDedupMode::ShapeSafe);

        let size = Opts::for_profile(Profile::ReleaseSize);
        let size_cfg = PassConfig::from_parts(&size, JirPassMask::ALL, PassGroupMask::EMPTY);
        assert!(size_cfg.link_dedup());
        assert_eq!(size_cfg.link_dedup_mode(), LinkDedupMode::Full);

        let fast = Opts::for_profile(Profile::ReleaseFast);
        let fast_cfg = PassConfig::from_parts(&fast, JirPassMask::ALL, PassGroupMask::EMPTY);
        assert!(!fast_cfg.link_dedup());
        assert_eq!(fast_cfg.link_dedup_mode(), LinkDedupMode::Off);

        let unprofiled = Opts::default().with_optimized();
        let unprofiled_cfg =
            PassConfig::from_parts(&unprofiled, JirPassMask::ALL, PassGroupMask::EMPTY);
        assert_eq!(unprofiled_cfg.link_dedup_mode(), LinkDedupMode::Full);

        let mut no_dedup_raw = speed.to_raw();
        no_dedup_raw.optimizer_passes = no_dedup_raw
            .optimizer_passes
            .without(OptimizerPass::LinkDedup);
        let no_dedup = no_dedup_raw.validate().unwrap();
        let no_dedup_cfg =
            PassConfig::from_parts(&no_dedup, JirPassMask::ALL, PassGroupMask::EMPTY);
        assert!(!no_dedup_cfg.link_dedup());
        assert_eq!(no_dedup_cfg.link_dedup_mode(), LinkDedupMode::Off);

        let disabled = PassGroupMask::parse("ABI-FLAT, soa_vec loop_opt");
        let jir_no_inline = JirPassMask::parse("constprop,pea,dce,range");
        let custom = PassConfig::from_parts(&speed, jir_no_inline, disabled);
        assert!(!custom.flat_abi());
        assert!(!custom.soa_vec());
        assert!(!custom.group_enabled(PassGroup::LoopOpt));
        assert!(custom.enum_repr());
        assert!(!custom.inline());
        assert!(!custom.devirt());
        assert!(custom.ssa_dce());
        assert!(custom.ssa_range());

        let dev = Opts::for_profile(Profile::Dev);
        let dev_cfg = PassConfig::from_parts(&dev, JirPassMask::ALL, PassGroupMask::EMPTY);
        assert!(!dev_cfg.is_optimized());
        assert!(!dev_cfg.o_group());
        assert!(!dev_cfg.flat_abi());
        assert!(!dev_cfg.enum_repr());
        assert!(!dev_cfg.sroa_ast());
    }

    #[test]
    fn pass_config_hash_reflects_env_masks() {
        let opts = Opts::for_profile(Profile::ReleaseSpeed);
        let hash_of = |cfg: PassConfig| {
            let mut h = Hasher128::new();
            cfg.hash_env_into(&mut h);
            h.finish()
        };
        let base = hash_of(PassConfig::from_parts(
            &opts,
            JirPassMask::ALL,
            PassGroupMask::EMPTY,
        ));
        let diff_group = hash_of(PassConfig::from_parts(
            &opts,
            JirPassMask::ALL,
            PassGroupMask::parse("loop_opt"),
        ));
        let diff_jir = hash_of(PassConfig::from_parts(
            &opts,
            JirPassMask::parse("dce"),
            PassGroupMask::EMPTY,
        ));
        assert_ne!(base, diff_group);
        assert_ne!(base, diff_jir);
        assert_ne!(diff_group, diff_jir);
    }

    #[test]
    fn jir_pass_loop_unroll_memo_slots_and_dynamic_witness_labels_preserve_env_mask() {
        assert_eq!(JirPass::LoopUnroll.step_name(), "loop-unroll");
        assert_eq!(JirPass::MemoSlots.step_name(), "memo-slots");
        assert_eq!(JirPass::DynamicWitness.step_name(), "dynamic-witness");
        // Non-env-selectable internal step labels must not perturb `MIRES_JIR_PASSES` default bits.
        assert_eq!(JirPassMask::ALL.raw_bits(), 0x00ff);
        assert!(!JirPassMask::ALL.contains(JirPass::LoopUnroll));
        assert!(!JirPassMask::ALL.contains(JirPass::MemoSlots));
        assert!(!JirPassMask::ALL.contains(JirPass::DynamicWitness));

        let speed = Opts::for_profile(Profile::ReleaseSpeed);
        let speed_cfg = PassConfig::from_parts(&speed, JirPassMask::ALL, PassGroupMask::EMPTY);
        assert!(speed_cfg.ssa_loop_unroll());
        assert!(speed_cfg.ssa_memo_slots());

        let no_loop =
            PassConfig::from_parts(&speed, JirPassMask::ALL, PassGroupMask::parse("loop_opt"));
        assert!(!no_loop.ssa_loop_unroll());
        assert!(no_loop.ssa_memo_slots());
    }

    #[test]
    fn release_fast_keeps_full_o2_passes_while_loop_opt_stays_release_speed_only() {
        let fast = Opts::for_profile(Profile::ReleaseFast);
        let speed = Opts::for_profile(Profile::ReleaseSpeed);
        let fast_cfg = PassConfig::from_parts(&fast, JirPassMask::ALL, PassGroupMask::EMPTY);
        let speed_cfg = PassConfig::from_parts(&speed, JirPassMask::ALL, PassGroupMask::EMPTY);

        assert!(fast_cfg.is_optimized());
        assert!(fast_cfg.o_group());
        assert!(fast_cfg.inline());
        assert!(fast_cfg.ssa_dce());
        assert!(fast_cfg.ssa_pea());
        assert_eq!(fast_cfg.max_pea_rounds(), 3);
        assert_eq!(speed_cfg.max_pea_rounds(), 3);

        assert!(fast_cfg.ssa_range());
        assert!(fast_cfg.ssa_gvn());
        assert!(fast_cfg.bstr_abi());
        assert!(fast_cfg.ascii_analysis());
        assert!(fast_cfg.compact_const_tables());
        assert!(fast_cfg.multi_round_inline());
        assert!(fast_cfg.multi_round_post_opt());

        assert!(!fast_cfg.ssa_bce_hoist());
        assert!(!fast_cfg.ssa_loop_unroll());
        assert!(speed_cfg.ssa_bce_hoist());
        assert!(speed_cfg.ssa_loop_unroll());
    }
}
