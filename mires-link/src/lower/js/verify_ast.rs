//! Independent JS-AST invariant verifier run when `crate::opt::witness::enabled()`.
//!
//! Runs after JS-AST lowering and post-passes (`sroa`, `fn_opt`, `loop_opt`, `post_opt`,
//! `i64_pair`, `bstr`, `coalesce`) to fail closed on malformed or unsound emitted JavaScript:
//!
//! 1. **Lexical scope integrity**:
//!    - No duplicate `let` / `const` / parameter / `catch` bindings in the same lexical block.
//!    - No reassignment (`=` or compound `op=`) to `const` bindings (respecting inner shadowing).
//!    - No `break` / `continue` targeting non-existent labels or invalid targets (e.g. unlabeled
//!      `continue` outside a loop, unlabeled `break` outside a loop/switch, or `continue` naming
//!      a non-loop label).
//!    - No undeclared compiler-temporary references (`$tN`, `$sN`, `$vN`, `$pN`, `$aN`, `$cN`,
//!      `$swN`, `$mcN`, `$hz_N`, `$he_N`, `$loc`, etc.) that are neither lexically declared nor
//!      known module globals.
//! 2. **Cross-call module-global safety** (commit `9eae874b` bug class):
//!    - Tracks mutable compiler scratch globals (`$__mires_i64_hi`, `$__mires_i64_ovf`,
//!      `$__mires_i64_rl`, `$__mires_i64_rh`, and flat-ABI spill registers `$r1..$rN`) with a
//!      forward intraprocedural dataflow analysis over branches, switches, labeled blocks,
//!      loops (fixed point), `try/catch`, short-circuit operators, and comma sequences.
//!    - Rejects reading an `i64_pair` scratch global after an intervening arbitrary call
//!      clobbered it or without a producer on every reaching path (catching both cross-call copy
//!      propagation and missing fast-path scratch writes).
//!    - Rejects reading a flat-ABI spill register `$rK` before any producer call/write, after
//!      clearing (`$rK = undefined`), or across a clobbering/loop-carried/divergent call, as
//!      well as writing `$rK = val` and calling a clobbering function prior to `return`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use mires_jsast::jsast::{
    self, walk_assign_target, walk_expr, ArgOrElem, ArrowBody, AssignTarget, BinOp, CompoundOp,
    Expr, Stmt, SwitchCase, UnOp, Visit,
};
use mires_object::item::JsName;
use mires_runtime::rt_helper::{RtSymbol, ShimHelper};

use super::ast_util::{
    expr_has_side_effect, expr_mentions_ident, is_panic_callee, is_pure_math_callee,
    negate_bool_expr, rt_shim_member, TypedArrayKind,
};
use super::i64_pair::{
    HELPER_BITS_TO_F64, HELPER_DIV, HELPER_DIVREM, HELPER_F2I, HELPER_F64_TO_BITS, HELPER_HI,
    HELPER_I64_F32, HELPER_MUL, HELPER_MUL_OVF, HELPER_OVF, HELPER_RH, HELPER_RL, HELPER_SDIV,
    HELPER_SDIVREM, HELPER_SREM, HELPER_U64_F32, HELPER_UDIV, HELPER_UDIVREM, HELPER_UREM,
};

/// One invariant violation detected in lowered JavaScript AST.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AstVerifyError {
    DuplicateBinding {
        name: String,
        context: String,
    },
    ConstReassignment {
        name: String,
    },
    InvalidBreak {
        label: Option<String>,
    },
    InvalidContinue {
        label: Option<String>,
    },
    UnknownLabel {
        kind: &'static str,
        label: String,
    },
    UndeclaredLocalTemp {
        name: String,
    },
    CrossCallScratchGlobal {
        name: String,
        detail: String,
    },
    CoalesceInterference {
        orig: String,
        slot: String,
        clobbered_by: Option<String>,
    },
    HoistedUseBeforeInit {
        name: String,
    },
    StaleHoistedProp {
        name: String,
        detail: String,
    },
    MissingCounterWriteback {
        name: String,
        detail: String,
    },
}

impl fmt::Display for AstVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateBinding { name, context } => {
                write!(f, "duplicate lexical binding `{name}` in {context}")
            }
            Self::ConstReassignment { name } => {
                write!(f, "reassignment to const binding `{name}`")
            }
            Self::InvalidBreak { label: None } => {
                f.write_str("unlabeled `break` outside a loop or switch")
            }
            Self::InvalidBreak { label: Some(label) } => {
                write!(f, "`break {label}` targets an invalid construct")
            }
            Self::InvalidContinue { label: None } => {
                f.write_str("unlabeled `continue` outside a loop")
            }
            Self::InvalidContinue { label: Some(label) } => {
                write!(f, "`continue {label}` targets non-loop label `{label}`")
            }
            Self::UnknownLabel { kind, label } => {
                write!(f, "`{kind} {label}` targets non-existent label `{label}`")
            }
            Self::UndeclaredLocalTemp { name } => {
                write!(f, "undeclared compiler temporary `{name}`")
            }
            Self::CrossCallScratchGlobal { name, detail } => {
                write!(f, "unsafe scratch global `{name}`: {detail}")
            }
            Self::CoalesceInterference {
                orig,
                slot,
                clobbered_by: Some(other),
            } => {
                write!(
                    f,
                    "coalesce interference reading `{orig}` from slot `{slot}` (clobbered by `{other}`)"
                )
            }
            Self::CoalesceInterference {
                orig,
                slot,
                clobbered_by: None,
            } => {
                write!(
                    f,
                    "coalesce interference reading `{orig}` from conflicting slot `{slot}`"
                )
            }
            Self::HoistedUseBeforeInit { name } => {
                write!(
                    f,
                    "hoisted temporary `{name}` read before definite initialization"
                )
            }
            Self::StaleHoistedProp { name, detail } => {
                write!(f, "stale hoisted property `{name}`: {detail}")
            }
            Self::MissingCounterWriteback { name, detail } => {
                write!(f, "missing counter writeback for `{name}`: {detail}")
            }
        }
    }
}

/// Optional contextual sets supplied by the lowering / link driver.
#[derive(Clone, Debug, Default)]
pub struct VerifyConfig<'a> {
    /// Flat-ABI spill register names allocated for this program (e.g. `$r1`, `$r2`).
    pub spills: &'a [JsName],
    /// When `true`, `spills` is the exact authoritative spill register set from `AbiPlan` and
    /// default `$r1..$rN` identifiers outside `spills` (such as user-exported statics or
    /// functions colliding with `$r1`) are not treated as spill registers.
    pub spills_exact: bool,
    /// Optional flat-ABI error-sentinel global name (e.g. `$se`) whose unique `Symbol` identity
    /// proves that `v === sentinel_err` can only hold on branches that may produce it.
    pub sentinel_err: Option<&'a str>,
    /// Known module-level global bindings (e.g. hoisted consts or `defined` items).
    pub known_globals: BTreeSet<&'a str>,
}

/// Proof token attesting that every hoisted property temporary (`$hp_*`, `$hb_*`, `$ho_*`,
/// `$hl_*`, `$hi_*`) in a function declaration passed full pre-cleanup freshness verification
/// directly on the post-`post_opt` AST (before `fn_opt::run_post_speed_cleanup_if_changed` folds
/// fresh `{ $b, $o, $l }` / `__rt.box` / `__rt.sfp` wrappers into pre-loop snapshot assignments
/// and before `outline_switch` extracts switch arms).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HoistedFreshnessProof(());

/// Controls whether hoisted property temporaries (`$hp_*`, `$hb_*`, `$ho_*`, `$hl_*`, `$hi_*`)
/// are checked for staleness across mutating calls and aliased writes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum HoistedPropFreshness {
    /// Full verification: prove every hoisted property stays fresh across every effect barrier.
    #[default]
    Full,
    /// Post-cleanup verification after [`verify_hoisted_freshness_if_present`] already proved
    /// property freshness on the pre-cleanup AST. Still enforces `HoistedUseBeforeInit`,
    /// `MissingCounterWriteback`, and all lexical/control-flow/scratch/spill invariants.
    VerifiedPreCleanup(HoistedFreshnessProof),
}

/// Optional pre-coalesce loop-hoisting invariant configuration.
///
/// Kept separate from [`VerifyConfig`] so post-coalesce and post-minification verification sites
/// skip hoisted-temp tracking while pre-coalesce lowering supplies immutable slice descriptor and
/// read-only callee facts.
#[derive(Clone, Debug, Default)]
pub struct HoistedVerifyConfig<'a> {
    /// Non-flat slice descriptors (`&[T]` / `&mut [T]`) whose `$b`/`$o`/`$l` descriptor fields
    /// are immutable throughout the function.
    pub immutable_slices: Option<&'a HashSet<String>>,
    /// Proven read-only compiled callees that cannot mutate heap properties.
    pub readonly_callees: Option<&'a BTreeSet<JsName>>,
    /// Whether property staleness checking is still required on this pass.
    pub prop_freshness: HoistedPropFreshness,
}

/// Verifies a lowered top-level declaration (`Stmt::FunctionDecl`, `Stmt::Const`, etc.).
pub fn verify_decl(decl: &Stmt, cfg: &VerifyConfig<'_>) -> Result<(), Vec<AstVerifyError>> {
    verify_decl_inner(decl, cfg, None)
}

/// Verifies a lowered top-level declaration together with pre-coalesce hoisted-temp invariants
/// (dominance/definite-initialization, property freshness across effect barriers, and promoted
/// scalar counter `$lp_*` writebacks).
pub fn verify_decl_with_hoisted(
    decl: &Stmt,
    cfg: &VerifyConfig<'_>,
    hoisted: &HoistedVerifyConfig<'_>,
) -> Result<(), Vec<AstVerifyError>> {
    verify_decl_inner(decl, cfg, Some(hoisted))
}

/// When `decl` references any hoisted property temporary (`$hp_*`, `$hb_*`, `$ho_*`, `$hl_*`,
/// `$hi_*`), runs full hoisted verification and mints [`HoistedFreshnessProof`] on success.
///
/// Returns `Ok(None)` without running the dataflow fixpoint when `decl` contains no hoisted
/// property temporaries, leaving the caller to run [`HoistedPropFreshness::Full`] on the final
/// declaration.
pub fn verify_hoisted_freshness_if_present(
    decl: &Stmt,
    cfg: &VerifyConfig<'_>,
    immutable_slices: Option<&HashSet<String>>,
    readonly_callees: Option<&BTreeSet<JsName>>,
) -> Result<Option<HoistedFreshnessProof>, Vec<AstVerifyError>> {
    let presence = scan_decl_scratch_presence(decl, cfg, true);
    if !presence.flags.has(PresenceFlags::HOISTED_PROP) {
        return Ok(None);
    }
    let hoisted = HoistedVerifyConfig {
        immutable_slices,
        readonly_callees,
        prop_freshness: HoistedPropFreshness::Full,
    };
    let mut verifier = AstVerifier::new(cfg, Some(&hoisted), presence);
    let mut state = FlowScratch::default();
    verifier.check_stmt(decl, &mut state);
    if verifier.errors.is_empty() {
        Ok(Some(HoistedFreshnessProof(())))
    } else {
        Err(verifier.errors)
    }
}

fn verify_decl_inner(
    decl: &Stmt,
    cfg: &VerifyConfig<'_>,
    hoisted: Option<&HoistedVerifyConfig<'_>>,
) -> Result<(), Vec<AstVerifyError>> {
    let presence = scan_decl_scratch_presence(decl, cfg, hoisted.is_some());
    let mut verifier = AstVerifier::new(cfg, hoisted, presence);
    let mut state = FlowScratch::default();
    verifier.check_stmt(decl, &mut state);
    if verifier.errors.is_empty() {
        Ok(())
    } else {
        Err(verifier.errors)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct PresenceFlags(u8);

impl PresenceFlags {
    const SPILL_REF: u8 = 1 << 0;
    const I64_SCRATCH: u8 = 1 << 1;
    const SENTINEL_IDENT: u8 = 1 << 2;
    const HOISTED_TEMP: u8 = 1 << 3;
    const HOISTED_PROP: u8 = 1 << 4;

    #[inline]
    fn set(&mut self, bit: u8) {
        self.0 |= bit;
    }

    #[inline]
    const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
}

struct ScratchPresence {
    mentioned_cfg_spills: BTreeSet<String>,
    flags: PresenceFlags,
}

fn scan_decl_scratch_presence(
    decl: &Stmt,
    cfg: &VerifyConfig<'_>,
    check_hoisted: bool,
) -> ScratchPresence {
    struct Scanner<'a> {
        cfg_spills: BTreeSet<&'a str>,
        spills_exact: bool,
        check_hoisted: bool,
        sentinel_err: Option<&'a str>,
        out: ScratchPresence,
    }
    impl Scanner<'_> {
        #[inline]
        fn check_ident(&mut self, name: &str) {
            if name.starts_with('$') {
                if I64Scratch::from_name(name).is_some() {
                    self.out.flags.set(PresenceFlags::I64_SCRATCH);
                }
                if !self.spills_exact && is_default_spill_name(name) {
                    self.out.flags.set(PresenceFlags::SPILL_REF);
                }
                if self.check_hoisted {
                    if let Some(kind) = hoisted_temp_kind(name) {
                        self.out.flags.set(PresenceFlags::HOISTED_TEMP);
                        if kind == HoistedTempKind::Prop {
                            self.out.flags.set(PresenceFlags::HOISTED_PROP);
                        }
                    }
                }
            }
            if !self.cfg_spills.is_empty() && self.cfg_spills.contains(name) {
                self.out.flags.set(PresenceFlags::SPILL_REF);
                if !self.out.mentioned_cfg_spills.contains(name) {
                    self.out.mentioned_cfg_spills.insert(name.to_owned());
                }
            }
            if self.sentinel_err == Some(name) {
                self.out.flags.set(PresenceFlags::SENTINEL_IDENT);
            }
        }
    }
    impl Visit for Scanner<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if let Expr::Ident(name) = expr {
                self.check_ident(name);
            } else {
                walk_expr(self, expr);
            }
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            if let AssignTarget::Ident(name) = target {
                self.check_ident(name);
            } else {
                walk_assign_target(self, target);
            }
        }
    }

    let cfg_spills: BTreeSet<&str> = cfg.spills.iter().map(JsName::as_str).collect();
    let mut scanner = Scanner {
        cfg_spills,
        spills_exact: cfg.spills_exact,
        check_hoisted,
        sentinel_err: cfg.sentinel_err,
        out: ScratchPresence {
            mentioned_cfg_spills: BTreeSet::new(),
            flags: PresenceFlags::default(),
        },
    };
    scanner.visit_stmt(decl);
    scanner.out
}

/// Formats a non-empty list of AST verification errors into a concise diagnostic summary.
pub fn format_errors(errors: &[AstVerifyError]) -> String {
    let shown: Vec<String> = errors.iter().take(6).map(ToString::to_string).collect();
    if errors.len() > 6 {
        format!("{} (+{} more)", shown.join("; "), errors.len() - 6)
    } else {
        shown.join("; ")
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BindingKind {
    Param,
    Let,
    Const,
    Catch,
    Func,
}

/// Algebraic control-flow construct on the verifier stack.
///
/// Makes impossible combinations (`is_loop && is_switch`, unlabeled non-loop/non-switch,
/// `continue_states` on switches or blocks) unrepresentable.
#[derive(Clone, Debug)]
enum ControlKind {
    /// A `while` / `for (;;)` loop (optionally labeled); accepts unlabeled/labeled `break` and
    /// `continue`.
    Loop {
        label: Option<String>,
        continue_states: Vec<FlowScratch>,
    },
    /// An unlabeled `switch`; accepts unlabeled `break` only.
    Switch,
    /// A labeled non-loop statement; accepts labeled `break` only.
    LabeledBlock { label: String },
}

#[derive(Clone, Debug)]
struct ControlFrame {
    kind: ControlKind,
    break_states: Vec<FlowScratch>,
}

impl ControlFrame {
    fn loop_(label: Option<String>) -> Self {
        Self {
            kind: ControlKind::Loop {
                label,
                continue_states: Vec::new(),
            },
            break_states: Vec::new(),
        }
    }

    fn switch() -> Self {
        Self {
            kind: ControlKind::Switch,
            break_states: Vec::new(),
        }
    }

    fn labeled_block(label: String) -> Self {
        Self {
            kind: ControlKind::LabeledBlock { label },
            break_states: Vec::new(),
        }
    }

    fn label(&self) -> Option<&str> {
        match &self.kind {
            ControlKind::Loop { label, .. } => label.as_deref(),
            ControlKind::Switch => None,
            ControlKind::LabeledBlock { label } => Some(label.as_str()),
        }
    }

    fn accepts_unlabeled_break(&self) -> bool {
        matches!(self.kind, ControlKind::Loop { .. } | ControlKind::Switch)
    }

    fn continue_states_mut(&mut self) -> Option<&mut Vec<FlowScratch>> {
        match &mut self.kind {
            ControlKind::Loop {
                continue_states, ..
            } => Some(continue_states),
            ControlKind::Switch | ControlKind::LabeledBlock { .. } => None,
        }
    }
}

/// Canonical mutable scratch globals written by `i64_pair` helpers.
#[repr(usize)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum I64Scratch {
    Hi = 0,
    Ovf = 1,
    RemLo = 2,
    RemHi = 3,
}

impl I64Scratch {
    const COUNT: usize = 4;
    #[cfg(test)]
    const ALL: [Self; Self::COUNT] = [Self::Hi, Self::Ovf, Self::RemLo, Self::RemHi];

    const fn name(self) -> &'static str {
        match self {
            Self::Hi => HELPER_HI,
            Self::Ovf => HELPER_OVF,
            Self::RemLo => HELPER_RL,
            Self::RemHi => HELPER_RH,
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            HELPER_HI => Self::Hi,
            HELPER_OVF => Self::Ovf,
            HELPER_RL => Self::RemLo,
            HELPER_RH => Self::RemHi,
            _ => return None,
        })
    }

    const fn index(self) -> usize {
        self as usize
    }
}

/// Single-source registry of `$__mires_i64_*` / `$__mires_u64_*` helper functions and their
/// scratch-global effects.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum I64Helper {
    BitsToF64,
    U64ToF32,
    I64ToF32,
    Mul,
    Div,
    SDiv,
    UDiv,
    SRem,
    URem,
    F2i,
    F64ToBits,
    MulOvf,
    DivRem,
    SDivRem,
    UDivRem,
}

impl I64Helper {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            HELPER_BITS_TO_F64 => Self::BitsToF64,
            HELPER_U64_F32 => Self::U64ToF32,
            HELPER_I64_F32 => Self::I64ToF32,
            HELPER_MUL => Self::Mul,
            HELPER_DIV => Self::Div,
            HELPER_SDIV => Self::SDiv,
            HELPER_UDIV => Self::UDiv,
            HELPER_SREM => Self::SRem,
            HELPER_UREM => Self::URem,
            HELPER_F2I => Self::F2i,
            HELPER_F64_TO_BITS => Self::F64ToBits,
            HELPER_MUL_OVF => Self::MulOvf,
            HELPER_DIVREM => Self::DivRem,
            HELPER_SDIVREM => Self::SDivRem,
            HELPER_UDIVREM => Self::UDivRem,
            _ => return None,
        })
    }

    const fn is_pure(self) -> bool {
        matches!(self, Self::BitsToF64 | Self::U64ToF32 | Self::I64ToF32)
    }

    const fn produced_scratch(self) -> &'static [I64Scratch] {
        match self {
            Self::BitsToF64 | Self::U64ToF32 | Self::I64ToF32 => &[],
            Self::Mul
            | Self::Div
            | Self::SDiv
            | Self::UDiv
            | Self::SRem
            | Self::URem
            | Self::F2i
            | Self::F64ToBits => &[I64Scratch::Hi],
            Self::MulOvf => &[I64Scratch::Hi, I64Scratch::Ovf],
            Self::DivRem | Self::SDivRem | Self::UDivRem => {
                &[I64Scratch::Hi, I64Scratch::RemLo, I64Scratch::RemHi]
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum I64State {
    #[default]
    Unavailable,
    Valid,
    Clobbered,
}

impl I64State {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Valid, Self::Valid) => Self::Valid,
            (Self::Clobbered, _) | (_, Self::Clobbered) => Self::Clobbered,
            _ => Self::Unavailable,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SpillState {
    Unavailable,
    FromCall(u32),
    WrittenBySelf,
    ClobberedAfterSelfWrite,
    Clobbered,
}

impl SpillState {
    fn join(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        match (self, other) {
            (Self::ClobberedAfterSelfWrite, _) | (_, Self::ClobberedAfterSelfWrite) => {
                Self::ClobberedAfterSelfWrite
            }
            (Self::Clobbered, _) | (_, Self::Clobbered) => Self::Clobbered,
            (Self::FromCall(a), Self::FromCall(b)) if a != b => Self::Clobbered,
            _ => Self::Unavailable,
        }
    }
}

/// Path-sensitive spill provenance attached to a local holding a flat-ABI sentinel return (e.g.
/// `f = is_ascii ? __rt.bstr_of(...) : run_utf8_validation(...)`), refining spill validity on the
/// `f === sentinel_err` arm while still clobbering whenever an intervening call occurs.
#[derive(Clone, Debug, Eq, PartialEq)]
enum SentinelSpillState {
    /// Value is provably distinct from the unique `sentinel_err` symbol (`f === sentinel_err` is
    /// unreachable).
    NeverSentinel,
    /// Value can only equal `sentinel_err` along the branch whose spill register map is recorded
    /// here. Any subsequent clobbering call degrades every entry in this map in lockstep with
    /// `LiveScratch::spills`.
    OnlyOnCallSpills(BTreeMap<String, SpillState>),
}

fn join_spill_maps(
    a_map: &BTreeMap<String, SpillState>,
    b_map: &BTreeMap<String, SpillState>,
) -> BTreeMap<String, SpillState> {
    let mut spills = BTreeMap::new();
    for name in a_map.keys().chain(b_map.keys()) {
        if spills.contains_key(name) {
            continue;
        }
        let a = a_map.get(name).copied().unwrap_or(SpillState::Unavailable);
        let b = b_map.get(name).copied().unwrap_or(SpillState::Unavailable);
        let joined = a.join(b);
        if joined != SpillState::Unavailable {
            spills.insert(name.clone(), joined);
        }
    }
    spills
}

fn clobber_spill_map_for_catch(map: &BTreeMap<String, SpillState>) -> BTreeMap<String, SpillState> {
    let mut out = BTreeMap::new();
    for (name, st) in map {
        let next = match st {
            SpillState::Unavailable => SpillState::Unavailable,
            SpillState::WrittenBySelf | SpillState::ClobberedAfterSelfWrite => {
                SpillState::ClobberedAfterSelfWrite
            }
            SpillState::FromCall(_) | SpillState::Clobbered => SpillState::Clobbered,
        };
        if next != SpillState::Unavailable {
            out.insert(name.clone(), next);
        }
    }
    out
}

fn clobber_spill_map_for_call(
    map: &mut BTreeMap<String, SpillState>,
    all_spill_names: &BTreeSet<String>,
    producer: Option<u32>,
) {
    if map.is_empty() && (producer.is_none() || all_spill_names.is_empty()) {
        return;
    }
    map.retain(|_, st| {
        *st = match *st {
            SpillState::WrittenBySelf | SpillState::ClobberedAfterSelfWrite => {
                SpillState::ClobberedAfterSelfWrite
            }
            cur => match producer {
                Some(id) => SpillState::FromCall(id),
                None => match cur {
                    SpillState::Unavailable => SpillState::Unavailable,
                    _ => SpillState::Clobbered,
                },
            },
        };
        *st != SpillState::Unavailable
    });
    if let Some(id) = producer {
        for name in all_spill_names {
            if !map.contains_key(name) {
                map.insert(name.clone(), SpillState::FromCall(id));
            }
        }
    }
}

impl SentinelSpillState {
    fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::NeverSentinel, Self::NeverSentinel) => Self::NeverSentinel,
            (Self::NeverSentinel, Self::OnlyOnCallSpills(m))
            | (Self::OnlyOnCallSpills(m), Self::NeverSentinel) => Self::OnlyOnCallSpills(m.clone()),
            (Self::OnlyOnCallSpills(a), Self::OnlyOnCallSpills(b)) => {
                Self::OnlyOnCallSpills(join_spill_maps(a, b))
            }
        }
    }
}

/// Classification of compiler-hoisted local temporaries tracked by pre-coalesce AST verification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HoistedTempKind {
    /// Hoisted property or constant-index load (`$hp_*`, `$hb_*`, `$ho_*`, `$hl_*`, `$hi_*`):
    /// checked for both definite-initialization and property freshness across effect barriers.
    Prop,
    /// Promoted loop scalar counter (`$lp_*`):
    /// checked for both definite-initialization and dirty writeback at exits/barriers.
    Counter,
    /// Other loop-hoisted temporaries (`$hw_*`, `$ha_*`, `$hc_*`, `$hv_*`, `$hm_*`, `$fn_*`,
    /// `$iv_*`, `$hz_*`, `$gm_*`, `$df_*`, `$dp_*`, `$dr_*`, `$dd_*`, `$dv_*`):
    /// checked for definite-initialization.
    OtherInit,
}

fn hoisted_temp_kind(name: &str) -> Option<HoistedTempKind> {
    let rest = name.strip_prefix('$')?;
    for (prefix, kind) in [
        ("hp_", HoistedTempKind::Prop),
        ("hb_", HoistedTempKind::Prop),
        ("ho_", HoistedTempKind::Prop),
        ("hl_", HoistedTempKind::Prop),
        ("hi_", HoistedTempKind::Prop),
        ("lp_", HoistedTempKind::Counter),
        ("hw_", HoistedTempKind::OtherInit),
        ("ha_", HoistedTempKind::OtherInit),
        ("hc_", HoistedTempKind::OtherInit),
        ("hv_", HoistedTempKind::OtherInit),
        ("hm_", HoistedTempKind::OtherInit),
        ("fn_", HoistedTempKind::OtherInit),
        ("iv_", HoistedTempKind::OtherInit),
        ("hz_", HoistedTempKind::OtherInit),
        ("gm_", HoistedTempKind::OtherInit),
        ("df_", HoistedTempKind::OtherInit),
        ("dp_", HoistedTempKind::OtherInit),
        ("dr_", HoistedTempKind::OtherInit),
        ("dd_", HoistedTempKind::OtherInit),
        ("dv_", HoistedTempKind::OtherInit),
    ] {
        if let Some(digits) = rest.strip_prefix(prefix) {
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                return Some(kind);
            }
        }
    }
    None
}

/// Initialization state of a hoisted local temporary along reaching control-flow paths.
#[derive(Clone, Debug, PartialEq)]
enum HoistedInit {
    /// Definitely initialized on every reaching path.
    DefInit,
    /// Initialized whenever every conjunct guard in this list holds (from a guarded pre-loop
    /// `if (G) { $h = ...; }` hoist).
    Guarded(Vec<Expr>),
}

impl HoistedInit {
    fn join(&self, other: &Self) -> Option<Self> {
        match (self, other) {
            (Self::DefInit, Self::DefInit) => Some(Self::DefInit),
            // Loop backedge join: `pre_loop` holds `Guarded(G)` while the backedge (having
            // passed the loop-entry guard on iteration 0) holds `DefInit`.
            (Self::DefInit, Self::Guarded(g)) | (Self::Guarded(g), Self::DefInit) => {
                Some(Self::Guarded(g.clone()))
            }
            (Self::Guarded(a), Self::Guarded(b)) if a.iter().all(|g| b.contains(g)) => {
                Some(Self::Guarded(b.clone()))
            }
            (Self::Guarded(a), Self::Guarded(b)) if b.iter().all(|g| a.contains(g)) => {
                Some(Self::Guarded(a.clone()))
            }
            _ => None,
        }
    }
}

/// Property or constant-index key cached by a hoisted property temporary.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum HoistedPropKey {
    Named(String),
    ConstIndex(u32),
}

/// Freshness state of a hoisted property temporary (`$hp_*`, `$hb_*`, `$ho_*`, `$hl_*`, `$hi_*`).
#[derive(Clone, Debug, Eq, PartialEq)]
enum HoistedPropState {
    Valid {
        base: String,
        key: HoistedPropKey,
        is_slice_imm: bool,
    },
    Stale(&'static str),
}

impl HoistedPropState {
    fn join(&self, other: &Self) -> Option<Self> {
        match (self, other) {
            (
                Self::Valid {
                    base: b1,
                    key: k1,
                    is_slice_imm: s1,
                },
                Self::Valid {
                    base: b2,
                    key: k2,
                    is_slice_imm: s2,
                },
            ) if b1 == b2 && k1 == k2 => Some(Self::Valid {
                base: b1.clone(),
                key: k1.clone(),
                is_slice_imm: *s1 && *s2,
            }),
            (Self::Stale(reason), _) | (_, Self::Stale(reason)) => Some(Self::Stale(reason)),
            _ => None,
        }
    }
}

/// Active state of a promoted loop scalar counter (`$lp_*` mirroring `obj.prop`).
#[derive(Clone, Debug, Eq, PartialEq)]
struct CounterState {
    obj: String,
    prop: String,
    dirty: bool,
    /// Control-stack depth when `$lp_* = obj.prop` was first loaded prior to the loop.
    /// A `break`/`continue` targeting a frame index `< owner_ctrl_depth` bypasses the
    /// post-loop `obj.prop = $lp_*` writeback and must flush `dirty == false` first.
    owner_ctrl_depth: usize,
}

/// Forward dataflow state for pre-coalesce hoisted-temp invariants.
///
/// Remains completely empty (zero heap allocations) whenever hoisted checking is disabled or the
/// function contains no hoisted temporaries.
#[derive(Clone, Debug, Default, PartialEq)]
struct LiveHoisted {
    init: BTreeMap<String, HoistedInit>,
    props: BTreeMap<String, HoistedPropState>,
    counters: BTreeMap<String, CounterState>,
    fresh_objs: BTreeSet<String>,
    fresh_bufs: BTreeSet<String>,
    proven_nums: BTreeSet<String>,
    disjoint_pairs: BTreeSet<(String, String)>,
    /// `(ident, method)` pairs proven to hold a native read-only collection method
    /// (`Map.prototype.get`, `Map.prototype.has`, or `Set.prototype.has`) on every reaching path.
    native_methods: BTreeSet<(String, &'static str)>,
    local_values: BTreeMap<String, Expr>,
}

impl LiveHoisted {
    fn is_empty(&self) -> bool {
        self.init.is_empty()
            && self.props.is_empty()
            && self.counters.is_empty()
            && self.fresh_objs.is_empty()
            && self.fresh_bufs.is_empty()
            && self.proven_nums.is_empty()
            && self.disjoint_pairs.is_empty()
            && self.native_methods.is_empty()
            && self.local_values.is_empty()
    }

    fn join(&self, other: &Self) -> Self {
        if self.is_empty() && other.is_empty() {
            return Self::default();
        }
        let mut init = BTreeMap::new();
        for (name, a) in &self.init {
            if let Some(b) = other.init.get(name) {
                if let Some(joined) = a.join(b) {
                    init.insert(name.clone(), joined);
                }
            }
        }
        let mut props = BTreeMap::new();
        for name in self.props.keys().chain(other.props.keys()) {
            if props.contains_key(name) {
                continue;
            }
            match (self.props.get(name), other.props.get(name)) {
                (Some(a), Some(b)) => {
                    if let Some(joined) = a.join(b) {
                        props.insert(name.clone(), joined);
                    }
                }
                (Some(only), None) | (None, Some(only)) => {
                    if init.contains_key(name) {
                        props.insert(name.clone(), only.clone());
                    }
                }
                (None, None) => {}
            }
        }
        let mut counters = BTreeMap::new();
        for name in self.counters.keys().chain(other.counters.keys()) {
            if counters.contains_key(name) {
                continue;
            }
            match (self.counters.get(name), other.counters.get(name)) {
                (Some(a), Some(b)) if a.obj == b.obj && a.prop == b.prop => {
                    counters.insert(
                        name.clone(),
                        CounterState {
                            obj: a.obj.clone(),
                            prop: a.prop.clone(),
                            dirty: a.dirty || b.dirty,
                            owner_ctrl_depth: a.owner_ctrl_depth.min(b.owner_ctrl_depth),
                        },
                    );
                }
                (Some(c), None) | (None, Some(c)) if c.dirty => {
                    counters.insert(name.clone(), c.clone());
                }
                _ => {}
            }
        }
        let fresh_objs: BTreeSet<String> = self
            .fresh_objs
            .intersection(&other.fresh_objs)
            .cloned()
            .collect();
        let fresh_bufs: BTreeSet<String> = self
            .fresh_bufs
            .intersection(&other.fresh_bufs)
            .cloned()
            .collect();
        let proven_nums: BTreeSet<String> = self
            .proven_nums
            .intersection(&other.proven_nums)
            .cloned()
            .collect();
        let disjoint_pairs: BTreeSet<(String, String)> = self
            .disjoint_pairs
            .intersection(&other.disjoint_pairs)
            .cloned()
            .collect();
        let native_methods: BTreeSet<(String, &'static str)> = self
            .native_methods
            .intersection(&other.native_methods)
            .cloned()
            .collect();
        let mut local_values = BTreeMap::new();
        for (k, v) in &self.local_values {
            if other.local_values.get(k) == Some(v) {
                local_values.insert(k.clone(), v.clone());
            }
        }
        Self {
            init,
            props,
            counters,
            fresh_objs,
            fresh_bufs,
            proven_nums,
            disjoint_pairs,
            native_methods,
            local_values,
        }
    }

    fn resolve_alias<'a>(&'a self, name: &'a str) -> &'a str {
        let mut cur = name;
        for _ in 0..4 {
            match self.local_values.get(cur) {
                Some(Expr::Ident(next)) if next != cur => cur = next.as_str(),
                _ => break,
            }
        }
        cur
    }

    fn is_disjoint_pair(&self, a: &str, b: &str) -> bool {
        if self.disjoint_pairs.is_empty() {
            return false;
        }
        let check = |x: &str, y: &str| -> bool {
            if x == y {
                return false;
            }
            let pair = if x < y {
                (x.to_owned(), y.to_owned())
            } else {
                (y.to_owned(), x.to_owned())
            };
            self.disjoint_pairs.contains(&pair)
        };
        if check(a, b) {
            return true;
        }
        let ra = self.resolve_alias(a);
        let rb = self.resolve_alias(b);
        check(ra, rb) || check(a, rb) || check(ra, b)
    }

    fn insert_disjoint_pair(&mut self, a: &str, b: &str) {
        if a == b {
            return;
        }
        let pair = if a < b {
            (a.to_owned(), b.to_owned())
        } else {
            (b.to_owned(), a.to_owned())
        };
        self.disjoint_pairs.insert(pair);
    }

    fn escape_ident(&mut self, id: &str) {
        self.fresh_objs.remove(id);
        self.fresh_bufs.remove(id);
    }

    fn invalidate_ident_deps(&mut self, name: &str) {
        for st in self.props.values_mut() {
            if matches!(st, HoistedPropState::Valid { base, .. } if base == name) {
                *st = HoistedPropState::Stale("base local reassigned");
            }
        }
        self.init.retain(|_, init| match init {
            HoistedInit::DefInit => true,
            HoistedInit::Guarded(guards) => !guards.iter().any(|g| expr_mentions_ident(g, name)),
        });
        self.local_values
            .retain(|k, v| k != name && !expr_mentions_ident(v, name));
        self.disjoint_pairs.retain(|(a, b)| a != name && b != name);
        self.native_methods.retain(|(obj, _)| obj != name);
    }

    fn stale_for_prop_write(&mut self, obj_ident: Option<&str>, prop: &str) {
        let resolved_obj = obj_ident.map(|o| self.resolve_alias(o).to_owned());
        let obj_is_fresh = obj_ident.is_some_and(|o| self.fresh_objs.contains(o))
            || resolved_obj
                .as_deref()
                .is_some_and(|o| self.fresh_objs.contains(o));
        for st in self.props.values_mut() {
            if let HoistedPropState::Valid {
                base,
                key: HoistedPropKey::Named(p),
                is_slice_imm,
            } = st
            {
                if p != prop {
                    continue;
                }
                let is_direct = obj_ident == Some(base.as_str())
                    || resolved_obj.as_deref() == Some(base.as_str());
                if is_direct {
                    *st = HoistedPropState::Stale("property directly overwritten");
                } else if !*is_slice_imm && !obj_is_fresh && !self.fresh_objs.contains(base) {
                    *st = HoistedPropState::Stale("aliased property write");
                }
            }
        }
        self.init.retain(|_, init| match init {
            HoistedInit::DefInit => true,
            HoistedInit::Guarded(guards) => !guards.iter().any(|g| expr_reads_prop(g, prop)),
        });
        self.local_values.retain(|_, v| !expr_reads_prop(v, prop));
        self.native_methods.retain(|(_, m)| *m != prop);
    }

    fn stale_for_index_write(&mut self, object: &Expr, key: &Expr) {
        let obj_ident = match object {
            Expr::Ident(id) => Some(id.as_str()),
            _ => None,
        };
        let resolved_obj = obj_ident.map(|o| self.resolve_alias(o).to_owned());
        let const_k = exact_nonneg_u32_expr(key);
        let is_numeric_key = is_provably_numeric_index_expr(key, &self.proven_nums);
        let obj_is_fresh_buf = is_fresh_buf_expr(object, &self.fresh_bufs)
            || resolved_obj
                .as_deref()
                .is_some_and(|o| self.fresh_bufs.contains(o));
        let obj_is_buf_array = is_known_buf_array_expr(object)
            || obj_ident.is_some_and(|id| {
                matches!(
                    self.props.get(id),
                    Some(HoistedPropState::Valid {
                        key: HoistedPropKey::Named(p),
                        ..
                    }) if p == "buf" || p == mires_jsast::ptr::BUF
                )
            });

        let fresh_objs = &self.fresh_objs;
        let mut to_stale: Vec<(String, &'static str)> = Vec::new();
        for (h_name, st) in &self.props {
            let HoistedPropState::Valid {
                base,
                key: prop_key,
                is_slice_imm,
            } = st
            else {
                continue;
            };
            let is_direct =
                obj_ident == Some(base.as_str()) || resolved_obj.as_deref() == Some(base.as_str());
            match prop_key {
                HoistedPropKey::ConstIndex(k) => {
                    if is_direct {
                        if const_k.is_none_or(|wk| wk == *k) {
                            to_stale.push((h_name.clone(), "indexed element directly overwritten"));
                        }
                    } else if !obj_is_fresh_buf
                        && !obj_ident.is_some_and(|o| self.is_disjoint_pair(base, o))
                        && !resolved_obj
                            .as_deref()
                            .is_some_and(|o| self.is_disjoint_pair(base, o))
                    {
                        to_stale.push((h_name.clone(), "aliased indexed element write"));
                    }
                }
                HoistedPropKey::Named(prop) => {
                    let numeric_key_safe = is_numeric_key && is_non_numeric_prop_name(prop);
                    if !numeric_key_safe && !obj_is_buf_array {
                        if is_direct {
                            to_stale.push((h_name.clone(), "dynamic index write on property base"));
                        } else if !*is_slice_imm && !obj_is_fresh_buf && !fresh_objs.contains(base)
                        {
                            to_stale.push((h_name.clone(), "aliased dynamic index write"));
                        }
                    }
                }
            }
        }
        for (h_name, reason) in to_stale {
            self.props.insert(h_name, HoistedPropState::Stale(reason));
        }
        if !is_numeric_key && !obj_is_buf_array {
            self.init.retain(|_, init| match init {
                HoistedInit::DefInit => true,
                HoistedInit::Guarded(guards) => !guards
                    .iter()
                    .any(|g| expr_reads_mutable_member_or_index(g, &self.fresh_objs)),
            });
            self.local_values
                .retain(|_, v| !expr_reads_mutable_member_or_index(v, &self.fresh_objs));
            self.native_methods.clear();
        } else {
            self.init.retain(|_, init| match init {
                HoistedInit::DefInit => true,
                HoistedInit::Guarded(guards) => !guards.iter().any(expr_has_index),
            });
            self.local_values.retain(|_, v| !expr_has_index(v));
        }
    }

    fn stale_for_mutating_call(&mut self, reason: &'static str) {
        for st in self.props.values_mut() {
            if let HoistedPropState::Valid {
                base, is_slice_imm, ..
            } = st
            {
                if !*is_slice_imm && !self.fresh_objs.contains(base) {
                    *st = HoistedPropState::Stale(reason);
                }
            }
        }
        self.init.retain(|_, init| match init {
            HoistedInit::DefInit => true,
            HoistedInit::Guarded(guards) => !guards
                .iter()
                .any(|g| expr_reads_mutable_member_or_index(g, &self.fresh_objs)),
        });
        self.local_values
            .retain(|_, v| !expr_reads_mutable_member_or_index(v, &self.fresh_objs));
        self.native_methods.clear();
    }

    fn stale_const_indices_for_array_mutator(&mut self, recv: Option<&Expr>) {
        let recv_ident = match recv {
            Some(Expr::Ident(id)) => Some(id.as_str()),
            _ => None,
        };
        let resolved_recv = recv_ident.map(|o| self.resolve_alias(o).to_owned());
        let recv_is_fresh_buf = recv.is_some_and(|r| is_fresh_buf_expr(r, &self.fresh_bufs))
            || resolved_recv
                .as_deref()
                .is_some_and(|o| self.fresh_bufs.contains(o));
        let mut to_stale: Vec<String> = Vec::new();
        for (h_name, st) in &self.props {
            let HoistedPropState::Valid {
                base,
                key: HoistedPropKey::ConstIndex(_),
                ..
            } = st
            else {
                continue;
            };
            let is_direct = recv_ident == Some(base.as_str())
                || resolved_recv.as_deref() == Some(base.as_str());
            if is_direct
                || (!recv_is_fresh_buf
                    && !recv_ident.is_some_and(|o| self.is_disjoint_pair(base, o))
                    && !resolved_recv
                        .as_deref()
                        .is_some_and(|o| self.is_disjoint_pair(base, o)))
            {
                to_stale.push(h_name.clone());
            }
        }
        for h_name in to_stale {
            self.props.insert(
                h_name,
                HoistedPropState::Stale("array mutator call overwrote elements"),
            );
        }
        self.init.retain(|_, init| match init {
            HoistedInit::DefInit => true,
            HoistedInit::Guarded(guards) => !guards.iter().any(expr_has_index),
        });
        self.local_values.retain(|_, v| !expr_has_index(v));
    }
}

/// Live scratch-global and hoisted-temp dataflow state along a reachable control-flow path.
#[derive(Clone, Debug, Default, PartialEq)]
struct LiveScratch {
    i64: [I64State; I64Scratch::COUNT],
    spills: BTreeMap<String, SpillState>,
    sentinel_proof: BTreeMap<String, SentinelSpillState>,
    hoisted: LiveHoisted,
}

impl LiveScratch {
    fn i64_state(&self, scratch: I64Scratch) -> I64State {
        self.i64[scratch.index()]
    }

    fn set_i64_valid(&mut self, scratch: I64Scratch) {
        self.i64[scratch.index()] = I64State::Valid;
    }

    fn join(&self, other: &Self) -> Self {
        let mut i64 = [I64State::Unavailable; I64Scratch::COUNT];
        for (idx, slot) in i64.iter_mut().enumerate() {
            *slot = self.i64[idx].join(other.i64[idx]);
        }
        let spills = join_spill_maps(&self.spills, &other.spills);
        let mut sentinel_proof = BTreeMap::new();
        for (name, a) in &self.sentinel_proof {
            if let Some(b) = other.sentinel_proof.get(name) {
                sentinel_proof.insert(name.clone(), a.join(b));
            }
        }
        let hoisted = self.hoisted.join(&other.hoisted);
        Self {
            i64,
            spills,
            sentinel_proof,
            hoisted,
        }
    }

    fn clobber_for_catch(&self) -> Self {
        let mut out = Self::default();
        for (dst, src) in out.i64.iter_mut().zip(self.i64.iter()) {
            *dst = match src {
                I64State::Unavailable => I64State::Unavailable,
                I64State::Valid | I64State::Clobbered => I64State::Clobbered,
            };
        }
        out.spills = clobber_spill_map_for_catch(&self.spills);
        for (name, proof) in &self.sentinel_proof {
            let next = match proof {
                SentinelSpillState::NeverSentinel => SentinelSpillState::NeverSentinel,
                SentinelSpillState::OnlyOnCallSpills(m) => {
                    SentinelSpillState::OnlyOnCallSpills(clobber_spill_map_for_catch(m))
                }
            };
            out.sentinel_proof.insert(name.clone(), next);
        }
        out.hoisted = self.hoisted.clone();
        out
    }

    fn clobber_i64_all(&mut self) {
        for slot in &mut self.i64 {
            *slot = match *slot {
                I64State::Unavailable => I64State::Unavailable,
                I64State::Valid | I64State::Clobbered => I64State::Clobbered,
            };
        }
    }

    fn apply_i64_helper(&mut self, helper: I64Helper) {
        let produced = helper.produced_scratch();
        for (idx, slot) in self.i64.iter_mut().enumerate() {
            if produced.iter().any(|s| s.index() == idx) {
                *slot = I64State::Valid;
            } else if *slot == I64State::Valid {
                *slot = I64State::Clobbered;
            }
        }
    }

    fn clobber_spills_for_call(
        &mut self,
        all_spill_names: &BTreeSet<String>,
        producer: Option<u32>,
    ) {
        if self.spills.is_empty()
            && self.sentinel_proof.is_empty()
            && (producer.is_none() || all_spill_names.is_empty())
        {
            return;
        }
        clobber_spill_map_for_call(&mut self.spills, all_spill_names, producer);
        // Any intervening call clobbers spills stored under `OnlyOnCallSpills` too (never
        // upgrading them to the new call's producer id, since the local still holds the OLD result!).
        for proof in self.sentinel_proof.values_mut() {
            if let SentinelSpillState::OnlyOnCallSpills(map) = proof {
                if !map.is_empty() {
                    clobber_spill_map_for_call(map, all_spill_names, None);
                }
            }
        }
    }
}

/// Forward dataflow state for compiler scratch globals and hoisted temporaries across control flow.
#[derive(Clone, Debug, PartialEq)]
enum FlowScratch {
    /// Control flow has unconditionally terminated (`return`, `throw`, `break`, `continue`, or
    /// diverging call); no live scratch state exists.
    Unreachable,
    /// Control flow is reachable with tracked live scratch state.
    Reachable(Box<LiveScratch>),
}

impl Default for FlowScratch {
    fn default() -> Self {
        Self::Reachable(Box::default())
    }
}

impl FlowScratch {
    fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Unreachable, Self::Unreachable) => Self::Unreachable,
            (Self::Unreachable, Self::Reachable(r)) | (Self::Reachable(r), Self::Unreachable) => {
                Self::Reachable(r.clone())
            }
            (Self::Reachable(a), Self::Reachable(b)) => Self::Reachable(Box::new(a.join(b))),
        }
    }

    fn clobber_for_catch(&self) -> Self {
        match self {
            Self::Unreachable => Self::Unreachable,
            Self::Reachable(live) => Self::Reachable(Box::new(live.clobber_for_catch())),
        }
    }
}

/// Authoritative spill-register matching policy when flat-ABI spill tracking is enabled.
enum SpillMatcher {
    /// Only names in this set are spill registers (`VerifyConfig::spills_exact == true`).
    Exact(BTreeSet<String>),
    /// Names in this set plus any default `$r1..$rN` identifier are spill registers.
    ExactOrDefault(BTreeSet<String>),
}

impl SpillMatcher {
    fn names(&self) -> &BTreeSet<String> {
        match self {
            Self::Exact(names) | Self::ExactOrDefault(names) => names,
        }
    }

    fn record_name(&mut self, name: &str) {
        let names = match self {
            Self::Exact(names) | Self::ExactOrDefault(names) => names,
        };
        names.insert(name.to_owned());
    }

    fn matches(&self, name: &str) -> bool {
        match self {
            Self::Exact(names) => names.contains(name),
            Self::ExactOrDefault(names) => names.contains(name) || is_default_spill_name(name),
        }
    }
}

struct ScratchTrack<'a> {
    spills: Option<SpillMatcher>,
    track_i64: bool,
    track_hoisted: bool,
    prop_freshness: HoistedPropFreshness,
    sentinel_err: Option<&'a str>,
    immutable_slices: Option<&'a HashSet<String>>,
    readonly_callees: Option<&'a BTreeSet<JsName>>,
}

impl ScratchTrack<'_> {
    #[inline]
    const fn enabled(&self) -> bool {
        self.spills.is_some() || self.track_i64 || self.track_hoisted
    }
}

struct AstVerifier<'a> {
    known_globals: BTreeSet<&'a str>,
    scratch: ScratchTrack<'a>,
    scopes: Vec<BTreeMap<String, BindingKind>>,
    controls: Vec<ControlFrame>,
    catch_stack: Vec<FlowScratch>,
    loop_entry_guarded_values: Vec<(BTreeSet<String>, BTreeMap<String, Expr>)>,
    fn_depth: usize,
    errors: Vec<AstVerifyError>,
    emit_errors: bool,
    next_call_id: u32,
}

impl<'a> AstVerifier<'a> {
    fn new(
        cfg: &VerifyConfig<'a>,
        hoisted: Option<&HoistedVerifyConfig<'a>>,
        presence: ScratchPresence,
    ) -> Self {
        let spills = if presence.flags.has(PresenceFlags::SPILL_REF) {
            Some(if cfg.spills_exact {
                SpillMatcher::Exact(presence.mentioned_cfg_spills)
            } else {
                SpillMatcher::ExactOrDefault(presence.mentioned_cfg_spills)
            })
        } else {
            None
        };
        let track_i64 = presence.flags.has(PresenceFlags::I64_SCRATCH);
        let track_hoisted = hoisted.is_some() && presence.flags.has(PresenceFlags::HOISTED_TEMP);
        let sentinel_err = if (spills.is_some() || track_i64)
            && presence.flags.has(PresenceFlags::SENTINEL_IDENT)
        {
            cfg.sentinel_err
        } else {
            None
        };
        let (immutable_slices, readonly_callees, prop_freshness) = match hoisted {
            Some(h) if track_hoisted => (h.immutable_slices, h.readonly_callees, h.prop_freshness),
            _ => (None, None, HoistedPropFreshness::Full),
        };
        Self {
            known_globals: cfg.known_globals.clone(),
            scratch: ScratchTrack {
                spills,
                track_i64,
                track_hoisted,
                prop_freshness,
                sentinel_err,
                immutable_slices,
                readonly_callees,
            },
            scopes: Vec::new(),
            controls: Vec::new(),
            catch_stack: Vec::new(),
            loop_entry_guarded_values: Vec::new(),
            fn_depth: 0,
            errors: Vec::new(),
            emit_errors: true,
            next_call_id: 1,
        }
    }

    #[inline]
    fn track_scratch(&self) -> bool {
        self.scratch.enabled()
    }

    #[inline]
    fn try_depth(&self) -> usize {
        self.catch_stack.len()
    }

    fn join_into_enclosing_catch(&mut self, state: &FlowScratch) {
        if let Some(catch_accum) = self.catch_stack.last_mut() {
            let clobbered = state.clobber_for_catch();
            *catch_accum = catch_accum.join(&clobbered);
        }
    }

    fn record_error(&mut self, err: AstVerifyError) {
        if self.emit_errors && !self.errors.contains(&err) {
            self.errors.push(err);
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(BTreeMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn declare(&mut self, name: &str, kind: BindingKind, context: &str) {
        let Some(scope) = self.scopes.last_mut() else {
            return;
        };
        if scope.contains_key(name) {
            self.record_error(AstVerifyError::DuplicateBinding {
                name: name.to_owned(),
                context: context.to_owned(),
            });
        } else {
            scope.insert(name.to_owned(), kind);
        }
    }

    fn lookup_binding(&self, name: &str) -> Option<BindingKind> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(name).copied())
    }

    fn is_lexically_bound(&self, name: &str) -> bool {
        self.lookup_binding(name).is_some()
    }

    fn is_spill_register(&self, name: &str) -> bool {
        if self.is_lexically_bound(name) {
            return false;
        }
        self.scratch
            .spills
            .as_ref()
            .is_some_and(|m| m.matches(name))
    }

    fn is_i64_scratch(&self, name: &str) -> Option<I64Scratch> {
        if self.is_lexically_bound(name) {
            return None;
        }
        I64Scratch::from_name(name)
    }

    fn predeclare_block_functions(&mut self, stmts: &[Stmt]) {
        for stmt in stmts {
            if let Stmt::FunctionDecl { name, .. } = stmt {
                self.declare(name, BindingKind::Func, "block");
            }
        }
    }

    fn check_block_stmts(&mut self, stmts: &[Stmt], state: &mut FlowScratch) {
        self.predeclare_block_functions(stmts);
        for stmt in stmts {
            self.check_stmt(stmt, state);
        }
    }

    fn check_scoped_block(&mut self, stmts: &[Stmt], state: &mut FlowScratch) {
        self.push_scope();
        self.check_block_stmts(stmts, state);
        self.pop_scope();
    }

    fn check_function_body(&mut self, fn_name: Option<&str>, params: &[String], body: &[Stmt]) {
        let saved_controls = std::mem::take(&mut self.controls);
        let saved_catch_stack = std::mem::take(&mut self.catch_stack);
        let saved_loop_guarded = std::mem::take(&mut self.loop_entry_guarded_values);
        let saved_track_hoisted = self.scratch.track_hoisted;
        self.fn_depth += 1;
        // Loop hoisting only operates on the top-level function body, never inside nested
        // functions or arrows; keep lexical & scratch checks active inside nested bodies.
        if self.fn_depth > 1 {
            self.scratch.track_hoisted = false;
        }
        // Optional enclosing name scope so self-recursion resolves without colliding with params.
        if let Some(name) = fn_name {
            self.push_scope();
            if let Some(scope) = self.scopes.last_mut() {
                scope.insert(name.to_owned(), BindingKind::Func);
            }
        }
        self.push_scope();
        let mut fn_state = FlowScratch::default();
        for param in params {
            self.declare(param, BindingKind::Param, "parameter list");
            if self.scratch.track_hoisted && hoisted_temp_kind(param).is_some() {
                if let FlowScratch::Reachable(live) = &mut fn_state {
                    live.hoisted
                        .init
                        .insert(param.clone(), HoistedInit::DefInit);
                }
            }
        }
        self.check_block_stmts(body, &mut fn_state);
        if self.scratch.track_hoisted {
            self.check_dirty_counters_on_exit(&fn_state, "dirty counter at function exit", true);
        }
        self.pop_scope();
        if fn_name.is_some() {
            self.pop_scope();
        }
        self.fn_depth -= 1;
        self.scratch.track_hoisted = saved_track_hoisted;
        self.loop_entry_guarded_values = saved_loop_guarded;
        self.catch_stack = saved_catch_stack;
        self.controls = saved_controls;
    }

    fn check_stmt(&mut self, stmt: &Stmt, state: &mut FlowScratch) {
        match stmt {
            Stmt::ExprStmt(expr) => {
                self.check_expr(expr, state);
            }
            Stmt::Let(name, init) => {
                let proof = init
                    .as_ref()
                    .and_then(|expr| self.check_rhs_for_sentinel(expr, state));
                self.declare(name, BindingKind::Let, "block");
                self.update_local_sentinel_proof(name, proof, state);
                if self.scratch.track_hoisted {
                    match init {
                        Some(rhs) => self.on_hoisted_ident_assign(name, rhs, state),
                        None => self.on_hoisted_ident_redeclared(name, state),
                    }
                }
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    let proof = init
                        .as_ref()
                        .and_then(|expr| self.check_rhs_for_sentinel(expr, state));
                    self.declare(name, BindingKind::Let, "block");
                    self.update_local_sentinel_proof(name, proof, state);
                    if self.scratch.track_hoisted {
                        match init {
                            Some(rhs) => self.on_hoisted_ident_assign(name, rhs, state),
                            None => self.on_hoisted_ident_redeclared(name, state),
                        }
                    }
                }
            }
            Stmt::Const(name, init) => {
                let proof = self.check_rhs_for_sentinel(init, state);
                self.declare(name, BindingKind::Const, "block");
                self.update_local_sentinel_proof(name, proof, state);
                if self.scratch.track_hoisted {
                    self.on_hoisted_ident_assign(name, init, state);
                }
            }
            Stmt::Return(expr) => {
                if let Some(expr) = expr {
                    self.check_expr(expr, state);
                }
                if self.scratch.spills.is_some() {
                    if let FlowScratch::Reachable(live) = state {
                        for (name, st) in &live.spills {
                            if *st == SpillState::ClobberedAfterSelfWrite {
                                self.record_error(AstVerifyError::CrossCallScratchGlobal {
                                    name: name.clone(),
                                    detail: "written before an intervening call that clobbered it prior to `return`".to_owned(),
                                });
                            }
                        }
                    }
                }
                if self.scratch.track_hoisted {
                    if let (Some(expr), FlowScratch::Reachable(live)) = (expr, &mut *state) {
                        prune_fresh_escapes_expr(expr, &mut live.hoisted, self.try_depth());
                    }
                    self.check_dirty_counters_on_exit(state, "dirty counter on `return`", true);
                }
                if self.track_scratch() {
                    *state = FlowScratch::Unreachable;
                }
            }
            Stmt::Throw(expr) => {
                self.check_expr(expr, state);
                if self.scratch.track_hoisted {
                    if let FlowScratch::Reachable(live) = state {
                        prune_fresh_escapes_expr(expr, &mut live.hoisted, self.try_depth());
                    }
                    self.check_dirty_counters_on_exit(
                        state,
                        "dirty counter before `throw`",
                        self.try_depth() == 0,
                    );
                }
                if self.track_scratch() {
                    self.join_into_enclosing_catch(state);
                    *state = FlowScratch::Unreachable;
                }
            }
            Stmt::If(test, then_body, else_body) => {
                if !self.track_scratch() {
                    self.check_expr(test, state);
                    self.check_scoped_block(then_body, state);
                    if let Some(eb) = else_body {
                        self.check_scoped_block(eb, state);
                    }
                } else {
                    let (mut then_state, mut else_state) = self.check_cond_expr(test, state);
                    self.check_scoped_block(then_body, &mut then_state);
                    if let Some(eb) = else_body {
                        self.check_scoped_block(eb, &mut else_state);
                    }
                    *state = self.join_if_branches(test, &then_state, &else_state);
                }
            }
            Stmt::Switch(disc, cases) => {
                self.check_switch(disc, cases, state);
            }
            Stmt::Labeled(label, inner) => {
                self.check_labeled(label, inner, state);
            }
            Stmt::LoopForever(body) => {
                self.check_loop(None, None, body, state);
            }
            Stmt::While(cond, body) => {
                self.check_loop(None, Some(cond), body, state);
            }
            Stmt::Break(label) => {
                self.check_break(label.as_deref(), state);
                if self.track_scratch() {
                    *state = FlowScratch::Unreachable;
                }
            }
            Stmt::Continue(label) => {
                self.check_continue(label.as_deref(), state);
                if self.track_scratch() {
                    *state = FlowScratch::Unreachable;
                }
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                if !self.track_scratch() {
                    self.check_scoped_block(body, state);
                    self.push_scope();
                    self.declare(binding, BindingKind::Catch, "catch clause");
                    self.check_block_stmts(handler, state);
                    self.pop_scope();
                } else {
                    let pre_catch = state.clobber_for_catch();
                    self.catch_stack.push(pre_catch);
                    let mut try_state = state.clone();
                    self.check_scoped_block(body, &mut try_state);
                    let catch_accum = self.catch_stack.pop().expect("balanced catch stack");
                    let mut catch_state = catch_accum.join(&try_state.clobber_for_catch());
                    self.push_scope();
                    self.declare(binding, BindingKind::Catch, "catch clause");
                    if self.scratch.track_hoisted {
                        self.on_hoisted_ident_redeclared(binding, &mut catch_state);
                    }
                    self.check_block_stmts(handler, &mut catch_state);
                    self.pop_scope();
                    *state = try_state.join(&catch_state);
                }
            }
            Stmt::FunctionDecl { name, params, body } => {
                // Note: inside a block, `predeclare_block_functions` already declared `name`.
                // At top-level (`scopes.is_empty()`), this is the root function declaration.
                self.check_function_body(Some(name), params, body);
            }
            Stmt::Block(stmts) => {
                self.check_scoped_block(stmts, state);
            }
            Stmt::Import { .. } | Stmt::Comment(_) | Stmt::Loc(_) => {}
        }
    }

    fn check_switch(&mut self, disc: &Expr, cases: &[SwitchCase], state: &mut FlowScratch) {
        self.check_expr(disc, state);
        if !self.track_scratch() {
            self.controls.push(ControlFrame::switch());
            self.push_scope();
            for case in cases {
                self.predeclare_block_functions(case.body());
            }
            for case in cases {
                for test in case.tests() {
                    self.check_expr(test, state);
                }
                for stmt in case.body() {
                    self.check_stmt(stmt, state);
                }
            }
            self.pop_scope();
            self.controls.pop().expect("balanced control stack");
            return;
        }
        let entry = state.clone();
        self.controls.push(ControlFrame::switch());
        // All `case` clauses of a `switch` share one lexical scope in JS.
        self.push_scope();
        for case in cases {
            self.predeclare_block_functions(case.body());
        }
        let mut has_default = false;
        let mut fallthrough = FlowScratch::Unreachable;
        for case in cases {
            if case.is_default() {
                has_default = true;
            }
            let mut case_entry = entry.clone();
            for test in case.tests() {
                self.check_expr(test, &mut case_entry);
            }
            let mut cur = case_entry.join(&fallthrough);
            for stmt in case.body() {
                self.check_stmt(stmt, &mut cur);
            }
            fallthrough = cur;
        }
        self.pop_scope();
        let frame = self.controls.pop().expect("balanced control stack");
        let mut out = fallthrough;
        if !has_default {
            out = out.join(&entry);
        }
        for bs in &frame.break_states {
            out = out.join(bs);
        }
        *state = out;
    }

    fn check_labeled(&mut self, label: &str, inner: &Stmt, state: &mut FlowScratch) {
        match inner {
            Stmt::LoopForever(body) => {
                self.check_loop(Some(label), None, body, state);
            }
            Stmt::While(cond, body) => {
                self.check_loop(Some(label), Some(cond), body, state);
            }
            _ => {
                let frame = if is_labeled_loop(inner) {
                    ControlFrame::loop_(Some(label.to_owned()))
                } else {
                    ControlFrame::labeled_block(label.to_owned())
                };
                self.controls.push(frame);
                self.check_stmt(inner, state);
                let frame = self.controls.pop().expect("balanced control stack");
                for bs in &frame.break_states {
                    *state = state.join(bs);
                }
            }
        }
    }

    fn check_loop(
        &mut self,
        label: Option<&str>,
        cond: Option<&Expr>,
        body: &[Stmt],
        state: &mut FlowScratch,
    ) {
        // When the declaration references neither spill registers, `i64` scratch globals, nor
        // hoisted temporaries, dataflow state cannot affect any check; verify in one O(AST) pass
        // without fixpoint re-walks.
        if !self.track_scratch() {
            if let Some(cond_expr) = cond {
                self.check_expr(cond_expr, state);
            }
            self.controls
                .push(ControlFrame::loop_(label.map(ToOwned::to_owned)));
            self.check_scoped_block(body, state);
            self.controls.pop().expect("balanced control stack");
            return;
        }

        let pre_loop = state.clone();
        let saved_emit = self.emit_errors;
        let saved_call_id = self.next_call_id;
        let saved_errors_len = self.errors.len();
        let saved_spill_names_len = self.scratch.spills.as_ref().map_or(0, |s| s.names().len());
        let saved_catch_top = self.catch_stack.last().cloned();

        // Tentative iteration 0 with `saved_emit`: if header state and known spill set are
        // unchanged across the backedges, the fixpoint converged immediately and we avoid
        // repeating the entire loop subtree (turning O(2^D) converged nested loops into O(AST)).
        let (mut body_state, cond_exit) = match cond {
            Some(cond_expr) => {
                let (t_state, f_state) = self.check_cond_expr(cond_expr, &pre_loop);
                (t_state, Some(f_state))
            }
            None => (pre_loop.clone(), None),
        };
        self.controls
            .push(ControlFrame::loop_(label.map(ToOwned::to_owned)));
        self.check_scoped_block(body, &mut body_state);
        let frame = self.controls.pop().expect("balanced control stack");
        let mut backedge_only = body_state;
        if let ControlKind::Loop {
            continue_states, ..
        } = &frame.kind
        {
            for cs in continue_states {
                backedge_only = backedge_only.join(cs);
            }
        }
        let next_header = pre_loop.join(&backedge_only);
        let cur_spill_names_len = self.scratch.spills.as_ref().map_or(0, |s| s.names().len());
        if next_header == pre_loop && cur_spill_names_len == saved_spill_names_len {
            let mut exit_state = cond_exit.unwrap_or(FlowScratch::Unreachable);
            for bs in &frame.break_states {
                exit_state = exit_state.join(bs);
            }
            *state = exit_state;
            return;
        }

        let pushed_entry_guarded = self.push_iter0_promoted_guarded(&pre_loop, &backedge_only);

        // Backedge changed header state (or discovered a new spill name); discard tentative
        // errors from iteration 0, finish dry-run fixpoint, and run the final verifying pass.
        self.errors.truncate(saved_errors_len);
        self.emit_errors = false;
        let mut header_state = next_header;
        if header_state != pre_loop {
            for _ in 1..4 {
                // Reset call IDs on each iteration so identical call sites get stable ProducerIds.
                self.next_call_id = saved_call_id;
                if let (Some(slot), Some(saved)) =
                    (self.catch_stack.last_mut(), saved_catch_top.as_ref())
                {
                    *slot = saved.clone();
                }
                let mut iter_state = match cond {
                    Some(cond_expr) => self.check_cond_expr(cond_expr, &header_state).0,
                    None => header_state.clone(),
                };
                self.controls
                    .push(ControlFrame::loop_(label.map(ToOwned::to_owned)));
                self.check_scoped_block(body, &mut iter_state);
                let frame = self.controls.pop().expect("balanced control stack");
                let mut iter_next = pre_loop.join(&iter_state);
                if let ControlKind::Loop {
                    continue_states, ..
                } = &frame.kind
                {
                    for cs in continue_states {
                        iter_next = iter_next.join(cs);
                    }
                }
                if iter_next == header_state {
                    break;
                }
                header_state = iter_next;
            }
        }

        // Final verifying pass with converged header state.
        self.emit_errors = saved_emit;
        self.next_call_id = saved_call_id;
        if let (Some(slot), Some(saved)) = (self.catch_stack.last_mut(), saved_catch_top.as_ref()) {
            *slot = saved.clone();
        }
        let (mut body_state, cond_exit) = match cond {
            Some(cond_expr) => {
                let (t_state, f_state) = self.check_cond_expr(cond_expr, &header_state);
                (t_state, Some(f_state))
            }
            None => (header_state, None),
        };
        self.controls
            .push(ControlFrame::loop_(label.map(ToOwned::to_owned)));
        self.check_scoped_block(body, &mut body_state);
        let frame = self.controls.pop().expect("balanced control stack");
        if pushed_entry_guarded {
            self.loop_entry_guarded_values.pop();
        }

        let mut exit_state = cond_exit.unwrap_or(FlowScratch::Unreachable);
        for bs in &frame.break_states {
            exit_state = exit_state.join(bs);
        }
        *state = exit_state;
    }

    fn check_break(&mut self, label: Option<&str>, state: &FlowScratch) {
        let track = self.track_scratch();
        match label {
            None => {
                let found = self
                    .controls
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, f)| f.accepts_unlabeled_break())
                    .map(|(idx, _)| idx);
                if let Some(target_idx) = found {
                    if self.scratch.track_hoisted {
                        self.check_dirty_counters_on_jump(state, target_idx, "break");
                    }
                    if track {
                        self.controls[target_idx].break_states.push(state.clone());
                    }
                } else {
                    self.record_error(AstVerifyError::InvalidBreak { label: None });
                }
            }
            Some(target) => {
                let found = self
                    .controls
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, f)| f.label() == Some(target))
                    .map(|(idx, _)| idx);
                if let Some(target_idx) = found {
                    if self.scratch.track_hoisted {
                        self.check_dirty_counters_on_jump(state, target_idx, "break");
                    }
                    if track {
                        self.controls[target_idx].break_states.push(state.clone());
                    }
                } else {
                    self.record_error(AstVerifyError::UnknownLabel {
                        kind: "break",
                        label: target.to_owned(),
                    });
                }
            }
        }
    }

    fn check_continue(&mut self, label: Option<&str>, state: &FlowScratch) {
        let track = self.track_scratch();
        match label {
            None => {
                let found = self
                    .controls
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, f)| matches!(f.kind, ControlKind::Loop { .. }))
                    .map(|(idx, _)| idx);
                if let Some(target_idx) = found {
                    if self.scratch.track_hoisted {
                        self.check_dirty_counters_on_jump(state, target_idx, "continue");
                    }
                    if track {
                        if let Some(continue_states) =
                            self.controls[target_idx].continue_states_mut()
                        {
                            continue_states.push(state.clone());
                        }
                    }
                } else {
                    self.record_error(AstVerifyError::InvalidContinue { label: None });
                }
            }
            Some(target) => {
                let found = self
                    .controls
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, f)| f.label() == Some(target))
                    .map(|(idx, _)| idx);
                if let Some(target_idx) = found {
                    if matches!(self.controls[target_idx].kind, ControlKind::Loop { .. }) {
                        if self.scratch.track_hoisted {
                            self.check_dirty_counters_on_jump(state, target_idx, "continue");
                        }
                        if track {
                            if let Some(continue_states) =
                                self.controls[target_idx].continue_states_mut()
                            {
                                continue_states.push(state.clone());
                            }
                        }
                    } else {
                        self.record_error(AstVerifyError::InvalidContinue {
                            label: Some(target.to_owned()),
                        });
                    }
                } else {
                    self.record_error(AstVerifyError::UnknownLabel {
                        kind: "continue",
                        label: target.to_owned(),
                    });
                }
            }
        }
    }

    fn check_ident_read(&mut self, name: &str, state: &FlowScratch) {
        let lexically_bound = self.is_lexically_bound(name);
        if !lexically_bound && !self.known_globals.contains(name) && is_compiler_local_temp(name) {
            self.record_error(AstVerifyError::UndeclaredLocalTemp {
                name: name.to_owned(),
            });
            return;
        }
        if !self.track_scratch() {
            return;
        }
        let FlowScratch::Reachable(live) = state else {
            return;
        };
        if self.scratch.track_hoisted && lexically_bound {
            if let Some(kind) = hoisted_temp_kind(name) {
                if !matches!(live.hoisted.init.get(name), Some(HoistedInit::DefInit)) {
                    self.record_error(AstVerifyError::HoistedUseBeforeInit {
                        name: name.to_owned(),
                    });
                }
                if kind == HoistedTempKind::Prop
                    && matches!(self.scratch.prop_freshness, HoistedPropFreshness::Full)
                {
                    if let Some(HoistedPropState::Stale(reason)) = live.hoisted.props.get(name) {
                        self.record_error(AstVerifyError::StaleHoistedProp {
                            name: name.to_owned(),
                            detail: (*reason).to_owned(),
                        });
                    }
                }
                return;
            }
        }
        if self.scratch.track_i64 {
            if let Some(scratch) = self.is_i64_scratch(name) {
                match live.i64_state(scratch) {
                    I64State::Valid => {}
                    I64State::Clobbered => {
                        self.record_error(AstVerifyError::CrossCallScratchGlobal {
                            name: scratch.name().to_owned(),
                            detail: "read after an intervening call clobbered it".to_owned(),
                        });
                    }
                    I64State::Unavailable => {
                        self.record_error(AstVerifyError::CrossCallScratchGlobal {
                            name: scratch.name().to_owned(),
                            detail: "read without a preceding producer on all reaching paths"
                                .to_owned(),
                        });
                    }
                }
                return;
            }
        }
        if self.is_spill_register(name) {
            let st = live
                .spills
                .get(name)
                .copied()
                .unwrap_or(SpillState::Unavailable);
            match st {
                SpillState::FromCall(_) | SpillState::WrittenBySelf => {}
                SpillState::Clobbered | SpillState::ClobberedAfterSelfWrite => {
                    self.record_error(AstVerifyError::CrossCallScratchGlobal {
                        name: name.to_owned(),
                        detail: "spill register read after an intervening clobbering call"
                            .to_owned(),
                    });
                }
                SpillState::Unavailable => {
                    self.record_error(AstVerifyError::CrossCallScratchGlobal {
                        name: name.to_owned(),
                        detail:
                            "spill register read without a preceding producer on all reaching paths"
                                .to_owned(),
                    });
                }
            }
        }
    }

    fn check_ident_write(&mut self, name: &str, rhs_is_undefined: bool, state: &mut FlowScratch) {
        if let Some(kind) = self.lookup_binding(name) {
            if kind == BindingKind::Const {
                self.record_error(AstVerifyError::ConstReassignment {
                    name: name.to_owned(),
                });
            }
            return;
        }
        if !self.known_globals.contains(name) && is_compiler_local_temp(name) {
            self.record_error(AstVerifyError::UndeclaredLocalTemp {
                name: name.to_owned(),
            });
            return;
        }
        if !self.track_scratch() {
            return;
        }
        let FlowScratch::Reachable(live) = state else {
            return;
        };
        if self.scratch.track_i64 {
            if let Some(scratch) = self.is_i64_scratch(name) {
                live.set_i64_valid(scratch);
                return;
            }
        }
        if self.is_spill_register(name) {
            if let Some(spills) = self.scratch.spills.as_mut() {
                spills.record_name(name);
            }
            if rhs_is_undefined {
                live.spills.remove(name);
                for proof in live.sentinel_proof.values_mut() {
                    if let SentinelSpillState::OnlyOnCallSpills(map) = proof {
                        map.remove(name);
                    }
                }
            } else {
                live.spills
                    .insert(name.to_owned(), SpillState::WrittenBySelf);
                for proof in live.sentinel_proof.values_mut() {
                    if let SentinelSpillState::OnlyOnCallSpills(map) = proof {
                        map.insert(name.to_owned(), SpillState::WrittenBySelf);
                    }
                }
            }
        } else if !live.sentinel_proof.is_empty() {
            live.sentinel_proof.remove(name);
        }
    }

    fn check_assign_target_subexprs(&mut self, target: &AssignTarget, state: &mut FlowScratch) {
        match target {
            AssignTarget::Ident(_) => {}
            AssignTarget::Member { object: obj, .. } => self.check_expr(obj, state),
            AssignTarget::Index(obj, idx) => {
                self.check_expr(obj, state);
                self.check_expr(idx, state);
            }
        }
    }

    fn check_expr(&mut self, expr: &Expr, state: &mut FlowScratch) {
        match expr {
            Expr::Num(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Undefined
            | Expr::Null
            | Expr::Raw(_) => {}
            Expr::Ident(name) => {
                self.check_ident_read(name, state);
            }
            Expr::Member(obj, prop) => {
                self.check_expr(obj, state);
                if self.scratch.track_hoisted {
                    self.check_counter_direct_prop_read(obj, prop, state);
                }
            }
            Expr::Index(obj, idx) => {
                self.check_expr(obj, state);
                self.check_expr(idx, state);
                if self.scratch.track_hoisted {
                    if let Expr::Str(prop) = idx.as_ref() {
                        self.check_counter_direct_prop_read(obj, prop, state);
                    }
                }
            }
            Expr::Unary(_, inner) => {
                self.check_expr(inner, state);
            }
            Expr::Binary(op, lhs, rhs) => {
                if matches!(op, BinOp::And | BinOp::Or) && self.track_scratch() {
                    let (t_state, f_state) = self.check_cond_expr(expr, state);
                    *state = t_state.join(&f_state);
                } else {
                    self.check_expr(lhs, state);
                    self.check_expr(rhs, state);
                }
            }
            Expr::Cond(test, cons, alt) => {
                if !self.track_scratch() {
                    self.check_expr(test, state);
                    self.check_expr(cons, state);
                    self.check_expr(alt, state);
                } else {
                    let (mut cons_state, mut alt_state) = self.check_cond_expr(test, state);
                    self.check_expr(cons, &mut cons_state);
                    self.check_expr(alt, &mut alt_state);
                    *state = cons_state.join(&alt_state);
                }
            }
            Expr::Assign(lhs, rhs) => {
                if let AssignTarget::Ident(name) = lhs {
                    let proof = self.check_rhs_for_sentinel(rhs, state);
                    self.check_ident_write(name, matches!(rhs.as_ref(), Expr::Undefined), state);
                    self.update_local_sentinel_proof(name, proof, state);
                    if self.scratch.track_hoisted {
                        self.on_hoisted_ident_assign(name, rhs, state);
                    }
                } else {
                    self.check_assign_target_subexprs(lhs, state);
                    self.check_expr(rhs, state);
                    if self.scratch.track_hoisted {
                        self.on_hoisted_target_assign(lhs, rhs, false, state);
                    }
                }
            }
            Expr::CompoundAssign(op, lhs, rhs) => {
                if let AssignTarget::Ident(name) = lhs {
                    self.check_ident_read(name, state);
                    if matches!(op, CompoundOp::And | CompoundOp::Or) && self.track_scratch() {
                        let mut rhs_state = state.clone();
                        self.check_expr(rhs, &mut rhs_state);
                        self.check_ident_write(name, false, &mut rhs_state);
                        if self.scratch.track_hoisted {
                            self.on_hoisted_ident_compound_assign(name, rhs, &mut rhs_state);
                        }
                        *state = state.join(&rhs_state);
                    } else {
                        self.check_expr(rhs, state);
                        self.check_ident_write(name, false, state);
                        if self.scratch.track_hoisted {
                            self.on_hoisted_ident_compound_assign(name, rhs, state);
                        }
                    }
                } else {
                    self.check_assign_target_subexprs(lhs, state);
                    if self.scratch.track_hoisted {
                        self.check_counter_direct_target_read(lhs, state);
                    }
                    self.check_expr(rhs, state);
                    if self.scratch.track_hoisted {
                        self.on_hoisted_target_assign(lhs, rhs, true, state);
                    }
                }
            }
            Expr::Object(fields) => {
                for (_, val) in fields {
                    self.check_expr(val, state);
                }
            }
            Expr::Array(items) => {
                for item in items {
                    self.check_expr(item.expr(), state);
                }
            }
            Expr::Seq(items) => {
                for item in items {
                    self.check_expr(item, state);
                }
            }
            Expr::Arrow(params, body) => match body {
                ArrowBody::Expr(expr) => {
                    let ret = Stmt::Return(Some((**expr).clone()));
                    self.check_function_body(None, params, &[ret]);
                }
                ArrowBody::Block(stmts) => {
                    self.check_function_body(None, params, stmts);
                }
            },
            Expr::Call(callee, args) => {
                self.check_expr(callee, state);
                for arg in args {
                    self.check_expr(arg.expr(), state);
                }
                self.apply_call_effect(callee, args, false, state);
            }
            Expr::New(callee, args) => {
                self.check_expr(callee, state);
                for arg in args {
                    self.check_expr(arg.expr(), state);
                }
                self.apply_call_effect(callee, args, true, state);
            }
        }
    }

    fn apply_call_effect(
        &mut self,
        callee: &Expr,
        args: &[ArgOrElem],
        is_new: bool,
        state: &mut FlowScratch,
    ) {
        if !self.track_scratch() || matches!(state, FlowScratch::Unreachable) {
            return;
        }
        if is_diverging_call(callee, is_new, &self.scopes) {
            if self.scratch.track_hoisted {
                self.check_dirty_counters_on_exit(
                    state,
                    "dirty counter before diverging call",
                    self.try_depth() == 0,
                );
                if self.try_depth() > 0 {
                    if let FlowScratch::Reachable(live) = state {
                        live.hoisted
                            .stale_for_mutating_call("catchable diverging call inside try");
                    }
                    self.join_into_enclosing_catch(state);
                }
            }
            *state = FlowScratch::Unreachable;
            return;
        }
        if !is_new && self.scratch.track_hoisted && is_panic_callee(callee) {
            self.check_dirty_counters_on_exit(
                state,
                "dirty counter before panicking call",
                self.try_depth() == 0,
            );
            if self.try_depth() > 0 {
                if let FlowScratch::Reachable(live) = state {
                    live.hoisted
                        .stale_for_mutating_call("catchable panic call inside try");
                }
                self.join_into_enclosing_catch(state);
            }
            *state = FlowScratch::Unreachable;
            return;
        }
        if self.scratch.track_hoisted {
            self.apply_hoisted_call_effect(callee, args, is_new, state);
        }
        if is_pure_non_clobbering_call(callee, is_new, &self.scopes) {
            return;
        }
        let FlowScratch::Reachable(live) = state else {
            return;
        };
        if !is_new {
            if let Expr::Ident(name) = callee {
                if let Some(helper) = I64Helper::from_name(name) {
                    if !helper.is_pure() {
                        if self.scratch.track_i64 {
                            live.apply_i64_helper(helper);
                        }
                        return;
                    }
                }
            }
        }
        // Any other call may invoke compiled Rust code or helpers, clobbering all `i64_pair`
        // scratch globals and any self-written spill registers.
        if self.scratch.track_i64 {
            live.clobber_i64_all();
        }
        if let Some(spills) = &self.scratch.spills {
            let spill_producer = if is_new || is_known_non_abi_call(callee) {
                None
            } else {
                let id = self.next_call_id;
                self.next_call_id = self.next_call_id.wrapping_add(1).max(1);
                Some(id)
            };
            live.clobber_spills_for_call(spills.names(), spill_producer);
        }
    }

    fn apply_hoisted_call_effect(
        &mut self,
        callee: &Expr,
        args: &[ArgOrElem],
        is_new: bool,
        state: &mut FlowScratch,
    ) {
        let try_depth = self.try_depth();
        let has_spread = args.iter().any(ArgOrElem::is_spread);
        let counter_call_allowed =
            !has_spread && is_allowed_counter_call_for_verify(callee, is_new, &self.scopes);
        let mut dirty_names: Vec<String> = Vec::new();
        let mut should_join_catch = false;

        if let FlowScratch::Reachable(live) = state {
            let non_staling = !has_spread
                && is_non_staling_hoisted_call(
                    callee,
                    is_new,
                    &self.scopes,
                    self.scratch.readonly_callees,
                    &live.hoisted.native_methods,
                );
            prune_fresh_escapes_for_call(callee, args, is_new, try_depth, &mut live.hoisted);
            if !counter_call_allowed {
                let in_try = try_depth > 0;
                dirty_names.extend(
                    live.hoisted
                        .counters
                        .iter()
                        .filter(|(_, c)| {
                            c.dirty && (in_try || !live.hoisted.fresh_objs.contains(&c.obj))
                        })
                        .map(|(name, _)| name.clone()),
                );
            }
            if !non_staling {
                let shim = (!is_new && !has_spread)
                    .then(|| rt_shim_member(callee))
                    .flatten();
                if shim.is_some_and(is_nv_buf_realloc_helper) {
                    let arg0_ident = match args.first() {
                        Some(ArgOrElem::Value(Expr::Ident(v))) => Some(v.as_str()),
                        _ => None,
                    };
                    live.hoisted.stale_for_prop_write(arg0_ident, "buf");
                } else if shim == Some(ShimHelper::NvBoxTrackSlot) {
                    let recv = args.first().and_then(ArgOrElem::as_value);
                    live.hoisted.stale_const_indices_for_array_mutator(recv);
                } else if !has_spread && !is_new && is_array_element_mutator_call(callee) {
                    let recv = match callee {
                        Expr::Member(obj, _) => Some(obj.as_ref()),
                        _ => None,
                    };
                    live.hoisted.stale_const_indices_for_array_mutator(recv);
                } else {
                    live.hoisted
                        .stale_for_mutating_call("intervening mutating call");
                }
                should_join_catch = true;
            }
        }

        for name in dirty_names {
            self.record_error(AstVerifyError::MissingCounterWriteback {
                name,
                detail: "dirty counter before non-pure call".to_owned(),
            });
        }
        if should_join_catch {
            self.join_into_enclosing_catch(state);
        }
    }

    fn check_cond_expr(&mut self, expr: &Expr, state: &FlowScratch) -> (FlowScratch, FlowScratch) {
        match expr {
            Expr::Binary(BinOp::And, lhs, rhs) => {
                let (l_true, l_false) = self.check_cond_expr(lhs, state);
                let (r_true, r_false) = self.check_cond_expr(rhs, &l_true);
                (r_true, l_false.join(&r_false))
            }
            Expr::Binary(BinOp::Or, lhs, rhs) => {
                let (l_true, l_false) = self.check_cond_expr(lhs, state);
                let (r_true, r_false) = self.check_cond_expr(rhs, &l_false);
                (l_true.join(&r_true), r_false)
            }
            Expr::Unary(UnOp::Not, inner) => {
                let (i_true, i_false) = self.check_cond_expr(inner, state);
                (i_false, i_true)
            }
            Expr::Seq(items) if !items.is_empty() => {
                let mut cur = state.clone();
                for item in &items[..items.len() - 1] {
                    self.check_expr(item, &mut cur);
                }
                self.check_cond_expr(items.last().expect("non-empty seq"), &cur)
            }
            _ => {
                let mut cur = state.clone();
                self.check_expr(expr, &mut cur);
                let (mut t_state, mut e_state) = self.refine_branch_for_sentinel(expr, &cur);
                if self.scratch.track_hoisted {
                    self.refine_hoisted_branch_cond(expr, true, &mut t_state);
                    self.refine_hoisted_branch_cond(expr, false, &mut e_state);
                }
                (t_state, e_state)
            }
        }
    }

    fn refine_hoisted_branch_cond(&self, cond: &Expr, truth: bool, state: &mut FlowScratch) {
        let FlowScratch::Reachable(live) = state else {
            return;
        };
        let eff_cond = if truth {
            cond.clone()
        } else {
            negate_bool_expr(cond)
        };
        if let Expr::Binary(BinOp::StrictNe, l, r) = &eff_cond {
            if let (Expr::Ident(a), Expr::Ident(b)) = (l.as_ref(), r.as_ref()) {
                live.hoisted.insert_disjoint_pair(a, b);
            }
        } else if let Expr::Unary(UnOp::Not, inner) = &eff_cond {
            if let Expr::Binary(BinOp::StrictEq, l, r) = inner.as_ref() {
                if let (Expr::Ident(a), Expr::Ident(b)) = (l.as_ref(), r.as_ref()) {
                    live.hoisted.insert_disjoint_pair(a, b);
                }
            }
        }
        if let Some((obj, method)) =
            extract_native_collection_method_guard(&eff_cond, &|id| self.is_lexically_bound(id))
        {
            let resolved = live.hoisted.resolve_alias(&obj).to_owned();
            if resolved != obj {
                live.hoisted.native_methods.insert((resolved, method));
            }
            live.hoisted.native_methods.insert((obj, method));
        }
        if live.hoisted.init.is_empty() {
            return;
        }
        let local_vals = live.hoisted.local_values.clone();
        let expanded_eff = if local_vals.is_empty() {
            None
        } else {
            let expanded = subst_expr_bounded(&eff_cond, &local_vals, 12);
            (expanded != eff_cond).then_some(expanded)
        };
        for (name, init) in &mut live.hoisted.init {
            let HoistedInit::Guarded(guards) = init else {
                continue;
            };
            guards.retain(|g| {
                if cond_implies_single_guard(&eff_cond, g, &local_vals) {
                    return false;
                }
                for (promoted_names, entry_vals) in &self.loop_entry_guarded_values {
                    if promoted_names.contains(name)
                        && (cond_implies_single_guard(&eff_cond, g, entry_vals)
                            || expanded_eff
                                .as_ref()
                                .is_some_and(|exp| cond_implies_single_guard(exp, g, entry_vals)))
                    {
                        return false;
                    }
                }
                true
            });
            if guards.is_empty() {
                *init = HoistedInit::DefInit;
            }
        }
    }

    fn join_if_branches(
        &self,
        test: &Expr,
        then_state: &FlowScratch,
        else_state: &FlowScratch,
    ) -> FlowScratch {
        let mut joined = then_state.join(else_state);
        if !self.scratch.track_hoisted || expr_has_side_effect(test) || expr_has_nan(test) {
            return joined;
        }
        let (
            FlowScratch::Reachable(t_live),
            FlowScratch::Reachable(e_live),
            FlowScratch::Reachable(j_live),
        ) = (then_state, else_state, &mut joined)
        else {
            return joined;
        };
        let mut then_guards: Option<Vec<Expr>> = None;
        for (name, init) in &t_live.hoisted.init {
            if e_live.hoisted.init.contains_key(name) {
                continue;
            }
            let base_guards = then_guards.get_or_insert_with(|| flatten_and_conjuncts(test));
            let combined = match init {
                HoistedInit::DefInit => base_guards.clone(),
                HoistedInit::Guarded(inner) => {
                    let mut g = base_guards.clone();
                    g.extend(inner.iter().cloned());
                    g
                }
            };
            j_live
                .hoisted
                .init
                .insert(name.clone(), HoistedInit::Guarded(combined));
            if let Some(p) = t_live.hoisted.props.get(name) {
                j_live.hoisted.props.insert(name.clone(), p.clone());
            }
        }
        let mut else_guards: Option<Vec<Expr>> = None;
        for (name, init) in &e_live.hoisted.init {
            if t_live.hoisted.init.contains_key(name) {
                continue;
            }
            let base_guards = else_guards.get_or_insert_with(|| {
                let neg = negate_bool_expr(test);
                flatten_and_conjuncts(&neg)
            });
            let combined = match init {
                HoistedInit::DefInit => base_guards.clone(),
                HoistedInit::Guarded(inner) => {
                    let mut g = base_guards.clone();
                    g.extend(inner.iter().cloned());
                    g
                }
            };
            j_live
                .hoisted
                .init
                .insert(name.clone(), HoistedInit::Guarded(combined));
            if let Some(p) = e_live.hoisted.props.get(name) {
                j_live.hoisted.props.insert(name.clone(), p.clone());
            }
        }
        joined
    }

    fn on_hoisted_ident_redeclared(&self, name: &str, state: &mut FlowScratch) {
        let FlowScratch::Reachable(live) = state else {
            return;
        };
        live.hoisted.invalidate_ident_deps(name);
        live.hoisted.init.remove(name);
        live.hoisted.props.remove(name);
        live.hoisted.counters.remove(name);
        live.hoisted.fresh_objs.remove(name);
        live.hoisted.fresh_bufs.remove(name);
        live.hoisted.proven_nums.remove(name);
    }

    fn on_hoisted_ident_assign(&mut self, name: &str, rhs: &Expr, state: &mut FlowScratch) {
        let FlowScratch::Reachable(live) = state else {
            return;
        };
        let prop_src = extract_prop_source(rhs);
        let rhs_is_fresh_buf_prop = matches!(
            &prop_src,
            Some((base, HoistedPropKey::Named(p)))
                if (p == "buf" || p == mires_jsast::ptr::BUF) && live.hoisted.fresh_bufs.contains(base)
        );
        let rhs_is_fresh_obj = is_fresh_unaliased_rhs(rhs);
        let rhs_is_fresh_buf = is_fresh_vec_with_fresh_buf_rhs(rhs);
        let rhs_is_num = is_provably_numeric_index_expr(rhs, &live.hoisted.proven_nums);
        let kind = self
            .is_lexically_bound(name)
            .then(|| hoisted_temp_kind(name))
            .flatten();

        if !(kind == Some(HoistedTempKind::Prop) && rhs_is_fresh_buf_prop) {
            prune_fresh_escapes_expr(rhs, &mut live.hoisted, self.try_depth());
        }

        // If `name` is the container of a tracked dirty counter, overwriting `name` loses the
        // container reference before writing back `$lp_*`.
        let orphan_counters: Vec<String> = live
            .hoisted
            .counters
            .iter()
            .filter(|(_, c)| c.obj == name && c.dirty)
            .map(|(k, _)| k.clone())
            .collect();
        for c_name in orphan_counters {
            self.record_error(AstVerifyError::MissingCounterWriteback {
                name: c_name,
                detail: format!("counter base `{name}` reassigned while counter is dirty"),
            });
        }
        live.hoisted.counters.retain(|_, c| c.obj != name);

        live.hoisted.invalidate_ident_deps(name);
        if let Expr::Ident(src) = rhs {
            if src != name {
                let inherited: Vec<&'static str> = live
                    .hoisted
                    .native_methods
                    .iter()
                    .filter(|(obj, _)| obj == src)
                    .map(|(_, m)| *m)
                    .collect();
                for m in inherited {
                    live.hoisted.native_methods.insert((name.to_owned(), m));
                }
            }
        } else if let Expr::New(ctor, _) = rhs {
            if let Expr::Ident(ctor_name) = ctor.as_ref() {
                if !self.is_lexically_bound(ctor_name) {
                    match ctor_name.as_str() {
                        "Map" => {
                            live.hoisted.native_methods.insert((name.to_owned(), "get"));
                            live.hoisted.native_methods.insert((name.to_owned(), "has"));
                        }
                        "Set" => {
                            live.hoisted.native_methods.insert((name.to_owned(), "has"));
                        }
                        _ => {}
                    }
                }
            }
        }
        if is_simple_local_value_rhs(rhs, name) {
            live.hoisted
                .local_values
                .insert(name.to_owned(), rhs.clone());
        }
        if rhs_is_fresh_obj {
            live.hoisted.fresh_objs.insert(name.to_owned());
        } else {
            live.hoisted.fresh_objs.remove(name);
        }
        if rhs_is_fresh_buf || rhs_is_fresh_buf_prop {
            live.hoisted.fresh_bufs.insert(name.to_owned());
        } else {
            live.hoisted.fresh_bufs.remove(name);
        }
        if rhs_is_num {
            live.hoisted.proven_nums.insert(name.to_owned());
        } else {
            live.hoisted.proven_nums.remove(name);
        }

        match kind {
            Some(HoistedTempKind::Prop) => {
                live.hoisted
                    .init
                    .insert(name.to_owned(), HoistedInit::DefInit);
                if let Some((base, key)) = prop_src {
                    let is_slice_imm = matches!(&key, HoistedPropKey::Named(p) if is_slice_prop_name(p))
                        && self
                            .scratch
                            .immutable_slices
                            .is_some_and(|set| set.contains(&base));
                    live.hoisted.props.insert(
                        name.to_owned(),
                        HoistedPropState::Valid {
                            base,
                            key,
                            is_slice_imm,
                        },
                    );
                } else {
                    live.hoisted.props.remove(name);
                }
            }
            Some(HoistedTempKind::Counter) => {
                live.hoisted
                    .init
                    .insert(name.to_owned(), HoistedInit::DefInit);
                if let Some((obj, HoistedPropKey::Named(prop))) = prop_src {
                    if let Some(existing) = live.hoisted.counters.get_mut(name) {
                        if existing.obj == obj && existing.prop == prop {
                            existing.dirty = false;
                            return;
                        }
                    }
                    live.hoisted.counters.insert(
                        name.to_owned(),
                        CounterState {
                            obj,
                            prop,
                            dirty: false,
                            owner_ctrl_depth: self.controls.len(),
                        },
                    );
                } else if let Some(counter) = live.hoisted.counters.get_mut(name) {
                    counter.dirty = true;
                }
            }
            Some(HoistedTempKind::OtherInit) => {
                live.hoisted
                    .init
                    .insert(name.to_owned(), HoistedInit::DefInit);
            }
            None => {}
        }
    }

    fn on_hoisted_ident_compound_assign(
        &mut self,
        name: &str,
        rhs: &Expr,
        state: &mut FlowScratch,
    ) {
        let FlowScratch::Reachable(live) = state else {
            return;
        };
        prune_fresh_escapes_expr(rhs, &mut live.hoisted, self.try_depth());
        let still_num = live.hoisted.proven_nums.contains(name)
            && is_provably_numeric_index_expr(rhs, &live.hoisted.proven_nums);
        live.hoisted.invalidate_ident_deps(name);
        live.hoisted.fresh_objs.remove(name);
        live.hoisted.fresh_bufs.remove(name);
        if still_num {
            live.hoisted.proven_nums.insert(name.to_owned());
        } else {
            live.hoisted.proven_nums.remove(name);
        }
        if self.is_lexically_bound(name)
            && hoisted_temp_kind(name) == Some(HoistedTempKind::Counter)
        {
            if let Some(counter) = live.hoisted.counters.get_mut(name) {
                counter.dirty = true;
            }
        }
    }

    fn on_hoisted_target_assign(
        &mut self,
        lhs: &AssignTarget,
        rhs: &Expr,
        is_compound: bool,
        state: &mut FlowScratch,
    ) {
        let try_depth = self.try_depth();
        let mut should_join_catch = false;
        if let FlowScratch::Reachable(live) = state {
            prune_fresh_escapes_expr(rhs, &mut live.hoisted, try_depth);
            match lhs {
                AssignTarget::Ident(_) => {}
                AssignTarget::Member { object, prop } => {
                    let prop_str = prop.as_str();
                    if prop_str == "buf" {
                        if let Expr::Ident(id) = object.as_ref() {
                            live.hoisted.fresh_bufs.remove(id);
                        }
                    }
                    if !is_compound {
                        clear_dirty_counter_writeback(
                            &mut live.hoisted.counters,
                            &live.hoisted.local_values,
                            object,
                            prop_str,
                            rhs,
                        );
                    }
                    let obj_ident = match object.as_ref() {
                        Expr::Ident(id) => Some(id.as_str()),
                        _ => None,
                    };
                    live.hoisted.stale_for_prop_write(obj_ident, prop_str);
                    should_join_catch = true;
                }
                AssignTarget::Index(object, key) => {
                    prune_fresh_escapes_expr(key, &mut live.hoisted, try_depth);
                    if let Expr::Str(prop_str) = key.as_ref() {
                        if prop_str == "buf" {
                            if let Expr::Ident(id) = object.as_ref() {
                                live.hoisted.fresh_bufs.remove(id);
                            }
                        }
                        if !is_compound {
                            clear_dirty_counter_writeback(
                                &mut live.hoisted.counters,
                                &live.hoisted.local_values,
                                object,
                                prop_str,
                                rhs,
                            );
                        }
                        let obj_ident = match object.as_ref() {
                            Expr::Ident(id) => Some(id.as_str()),
                            _ => None,
                        };
                        live.hoisted.stale_for_prop_write(obj_ident, prop_str);
                    } else {
                        if !is_fresh_buf_expr(object, &live.hoisted.fresh_bufs) {
                            prune_fresh_escapes_expr(object, &mut live.hoisted, try_depth);
                        }
                        live.hoisted.stale_for_index_write(object, key);
                    }
                    should_join_catch = true;
                }
            }
        }
        if should_join_catch {
            self.join_into_enclosing_catch(state);
        }
    }

    fn check_counter_direct_prop_read(&mut self, obj: &Expr, prop: &str, state: &FlowScratch) {
        let FlowScratch::Reachable(live) = state else {
            return;
        };
        if live.hoisted.counters.is_empty() {
            return;
        }
        let Expr::Ident(obj_id) = obj else {
            return;
        };
        let dirty_names: Vec<String> = live
            .hoisted
            .counters
            .iter()
            .filter(|(_, c)| c.dirty && c.obj == *obj_id && c.prop == prop)
            .map(|(name, _)| name.clone())
            .collect();
        for name in dirty_names {
            self.record_error(AstVerifyError::MissingCounterWriteback {
                name,
                detail: format!("`{obj_id}.{prop}` read directly while promoted counter is dirty"),
            });
        }
    }

    fn check_counter_direct_target_read(&mut self, lhs: &AssignTarget, state: &FlowScratch) {
        match lhs {
            AssignTarget::Member { object, prop } => {
                self.check_counter_direct_prop_read(object, prop.as_str(), state);
            }
            AssignTarget::Index(object, key) => {
                if let Expr::Str(prop) = key.as_ref() {
                    self.check_counter_direct_prop_read(object, prop, state);
                }
            }
            AssignTarget::Ident(_) => {}
        }
    }

    fn check_dirty_counters_on_exit(
        &mut self,
        state: &FlowScratch,
        detail: &'static str,
        exempt_fresh_obj: bool,
    ) {
        let FlowScratch::Reachable(live) = state else {
            return;
        };
        if live.hoisted.counters.is_empty() {
            return;
        }
        let dirty_names: Vec<String> = live
            .hoisted
            .counters
            .iter()
            .filter(|(_, c)| {
                c.dirty && !(exempt_fresh_obj && live.hoisted.fresh_objs.contains(&c.obj))
            })
            .map(|(name, _)| name.clone())
            .collect();
        for name in dirty_names {
            self.record_error(AstVerifyError::MissingCounterWriteback {
                name,
                detail: detail.to_owned(),
            });
        }
    }

    fn push_iter0_promoted_guarded(
        &mut self,
        pre_loop: &FlowScratch,
        backedge_only: &FlowScratch,
    ) -> bool {
        if !self.scratch.track_hoisted {
            return false;
        }
        let FlowScratch::Reachable(pre_live) = pre_loop else {
            return false;
        };
        if pre_live.hoisted.local_values.is_empty() {
            return false;
        }
        let mut promoted = BTreeSet::new();
        for (name, init) in &pre_live.hoisted.init {
            if matches!(init, HoistedInit::Guarded(_)) {
                let backedge_def = match backedge_only {
                    FlowScratch::Unreachable => true,
                    FlowScratch::Reachable(b_live) => {
                        matches!(b_live.hoisted.init.get(name), Some(HoistedInit::DefInit))
                    }
                };
                if backedge_def {
                    promoted.insert(name.clone());
                }
            }
        }
        if promoted.is_empty() {
            return false;
        }
        self.loop_entry_guarded_values
            .push((promoted, pre_live.hoisted.local_values.clone()));
        true
    }

    fn check_dirty_counters_on_jump(
        &mut self,
        state: &FlowScratch,
        target_idx: usize,
        jump_kind: &'static str,
    ) {
        let FlowScratch::Reachable(live) = state else {
            return;
        };
        if live.hoisted.counters.is_empty() {
            return;
        }
        let dirty_names: Vec<String> = live
            .hoisted
            .counters
            .iter()
            .filter(|(_, c)| {
                c.dirty
                    && target_idx < c.owner_ctrl_depth
                    && !live.hoisted.fresh_objs.contains(&c.obj)
            })
            .map(|(name, _)| name.clone())
            .collect();
        for name in dirty_names {
            self.record_error(AstVerifyError::MissingCounterWriteback {
                name,
                detail: format!(
                    "dirty counter bypasses loop exit writeback via outer `{jump_kind}`"
                ),
            });
        }
    }

    fn update_local_sentinel_proof(
        &self,
        name: &str,
        proof: Option<SentinelSpillState>,
        state: &mut FlowScratch,
    ) {
        if self.scratch.sentinel_err.is_none() {
            return;
        }
        let FlowScratch::Reachable(live) = state else {
            return;
        };
        if self.is_spill_register(name) || self.is_i64_scratch(name).is_some() {
            return;
        }
        match proof {
            Some(p) => {
                live.sentinel_proof.insert(name.to_owned(), p);
            }
            None => {
                live.sentinel_proof.remove(name);
            }
        }
    }

    fn is_provably_non_sentinel(&self, expr: &Expr, state: &FlowScratch) -> bool {
        match expr {
            Expr::Num(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Undefined
            | Expr::Null
            | Expr::Object(_)
            | Expr::Array(_)
            | Expr::Arrow(..) => true,
            Expr::Unary(..) => true,
            Expr::Binary(op, _, _) => !matches!(op, BinOp::And | BinOp::Or),
            Expr::Ident(name) => {
                matches!(
                    state,
                    FlowScratch::Reachable(live)
                        if matches!(
                            live.sentinel_proof.get(name),
                            Some(SentinelSpillState::NeverSentinel)
                        )
                )
            }
            Expr::Call(callee, _) => {
                if let Expr::Member(obj, prop) = callee.as_ref() {
                    if matches!(obj.as_ref(), Expr::Ident(base) if base == "__rt")
                        && !self.is_lexically_bound("__rt")
                    {
                        return matches!(
                            prop.as_str(),
                            "bstr_of"
                                | "bstr_char"
                                | "bstr_bytes"
                                | "bstr_bytes_const"
                                | "bstr_from_bytes"
                        );
                    }
                    if prop == "slice" {
                        return true;
                    }
                }
                false
            }
            Expr::Seq(items) => items
                .last()
                .is_some_and(|e| self.is_provably_non_sentinel(e, state)),
            _ => false,
        }
    }

    fn check_rhs_for_sentinel(
        &mut self,
        rhs: &Expr,
        state: &mut FlowScratch,
    ) -> Option<SentinelSpillState> {
        if self.scratch.sentinel_err.is_none() {
            self.check_expr(rhs, state);
            return None;
        }
        if let Expr::Cond(test, cons, alt) = rhs {
            let (mut cons_state, mut alt_state) = self.check_cond_expr(test, state);
            let cons_non_sent = self.is_provably_non_sentinel(cons, &cons_state);
            self.check_expr(cons, &mut cons_state);
            let alt_non_sent = self.is_provably_non_sentinel(alt, &alt_state);
            self.check_expr(alt, &mut alt_state);
            let proof = match (cons_non_sent, alt_non_sent) {
                (true, true) => Some(SentinelSpillState::NeverSentinel),
                (true, false) => match &alt_state {
                    FlowScratch::Unreachable => Some(SentinelSpillState::NeverSentinel),
                    FlowScratch::Reachable(live) => {
                        Some(SentinelSpillState::OnlyOnCallSpills(live.spills.clone()))
                    }
                },
                (false, true) => match &cons_state {
                    FlowScratch::Unreachable => Some(SentinelSpillState::NeverSentinel),
                    FlowScratch::Reachable(live) => {
                        Some(SentinelSpillState::OnlyOnCallSpills(live.spills.clone()))
                    }
                },
                (false, false) => None,
            };
            *state = cons_state.join(&alt_state);
            return proof;
        }
        let non_sent = self.is_provably_non_sentinel(rhs, state);
        self.check_expr(rhs, state);
        non_sent.then_some(SentinelSpillState::NeverSentinel)
    }

    fn match_sentinel_cmp<'b>(&self, test: &'b Expr) -> Option<(&'b str, bool)> {
        let sentinel = self.scratch.sentinel_err?;
        if self.is_lexically_bound(sentinel) {
            return None;
        }
        let Expr::Binary(op, lhs, rhs) = test else {
            return None;
        };
        let is_eq = match op {
            BinOp::StrictEq => true,
            BinOp::StrictNe => false,
            _ => return None,
        };
        match (lhs.as_ref(), rhs.as_ref()) {
            (Expr::Ident(var), Expr::Ident(s)) if s == sentinel && var != sentinel => {
                Some((var.as_str(), is_eq))
            }
            (Expr::Ident(s), Expr::Ident(var)) if s == sentinel && var != sentinel => {
                Some((var.as_str(), is_eq))
            }
            _ => None,
        }
    }

    fn refine_branch_for_sentinel(
        &self,
        test: &Expr,
        state: &FlowScratch,
    ) -> (FlowScratch, FlowScratch) {
        let mut then_state = state.clone();
        let mut else_state = state.clone();
        let Some((var, is_eq)) = self.match_sentinel_cmp(test) else {
            return (then_state, else_state);
        };
        let FlowScratch::Reachable(live) = state else {
            return (then_state, else_state);
        };
        let Some(proof) = live.sentinel_proof.get(var) else {
            return (then_state, else_state);
        };
        let refined_eq = match proof {
            SentinelSpillState::NeverSentinel => FlowScratch::Unreachable,
            SentinelSpillState::OnlyOnCallSpills(call_spills) => {
                let mut refined = live.clone();
                refined.spills = call_spills.clone();
                FlowScratch::Reachable(refined)
            }
        };
        if is_eq {
            then_state = refined_eq;
        } else {
            else_state = refined_eq;
        }
        (then_state, else_state)
    }
}

fn is_labeled_loop(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::LoopForever(..) | Stmt::While(..) => true,
        Stmt::Labeled(_, inner) => is_labeled_loop(inner),
        _ => false,
    }
}

fn is_default_spill_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("$r") else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
}

/// Returns `true` when `name` matches one of the compiler's local temporary naming patterns
/// (e.g. `$t0`, `$s1`, `$v2`, `$p0`, `$a0`, `$c0`, `$sw0`, `$mc0`, `$hp_0`, `$hb_0`, `$lp_0`,
/// `$hz_0`, `$he_0`, `$loc`).
fn is_compiler_local_temp(name: &str) -> bool {
    if name == "$loc" {
        return true;
    }
    let Some(rest) = name.strip_prefix('$') else {
        return false;
    };
    // Exclude known module-level globals and Rust-mangled item names (`$__mires_*`, `$BI_*`,
    // `$hc0`, `$ur*`, `$es_h*`, `$ol_*`, `$mires_*`, `$se`, `$r1`, `$LT$...`, `...$h<16hex>`).
    // Keep `$hc_<digits>` (SoA local column temps; module-level `$hc_<digits>` hoisted consts
    // are always listed in `VerifyConfig::known_globals`) while excluding `$hc0` (no underscore)
    // and partition-hashed `$hc_h*` (non-digit tail).
    if rest.starts_with("__mires_")
        || rest.starts_with("BI_")
        || rest.starts_with("BI$")
        || (rest.starts_with("hc") && !rest.starts_with("hc_"))
        || rest.starts_with("ur")
        || rest.starts_with("es_h")
        || rest.starts_with("ol_")
        || rest.starts_with("mires_")
        || rest == "se"
        || rest.starts_with("se$")
        || rest.starts_with("ms$")
        || rest.starts_with("LT$")
        || rest.starts_with("GT$")
        || rest.starts_with("SP$")
        || rest.starts_with("C$")
        || rest.starts_with("RF$")
        || rest.starts_with("LP$")
        || rest.starts_with("RP$")
        || rest.contains("..")
    {
        return false;
    }
    if rest.starts_with("eb_") {
        return true;
    }
    // Strip optional flat-ABI / i64-pair / i128-limb lane suffix or collision suffix (`$lo`,
    // `$hi`, `$l0..$l3`, `$buf`, `$off`, `$len`, `$1`).
    let stem = match rest.split_once('$') {
        Some((head, tail))
            if matches!(
                tail,
                "lo" | "hi" | "l0" | "l1" | "l2" | "l3" | "buf" | "off" | "len"
            ) || (!tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit())) =>
        {
            head
        }
        Some(_) => return false,
        None => rest,
    };
    for prefix in [
        "hp_", "hb_", "ho_", "hl_", "hw_", "ha_", "hc_", "hv_", "hi_", "hm_", "fn_", "lp_", "iv_",
        "sb_", "so_", "gm_", "df_", "dp_", "dr_", "dd_", "dv_", "cp_si_", "cp_di_", "cp_or_",
        "cp_p_", "cp_sb_", "cp_db_", "cp_ss_", "cp_se_", "cp_ds_", "cp_de_", "hz_", "he_", "sw",
        "mc", "ms", "ta", "te", "to", "fp", "fa", "fl", "fr", "nl", "nr", "t", "s", "v", "p", "a",
        "c", "k", "b", "e", "i", "l",
    ] {
        if let Some(digits) = stem.strip_prefix(prefix) {
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                return true;
            }
        }
    }
    false
}

/// Matches the ES2018 hoisted-BigInt guard throw helper (`$BI_no` or `$BI$<k>_no`),
/// synthesized by `lower::bigint::BigIntNames::support` as `function <no>() { throw BigInt(); }`.
fn is_bigint_no_helper(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("$BI") else {
        return false;
    };
    if rest == "_no" {
        return true;
    }
    let Some(mid) = rest.strip_prefix('$').and_then(|s| s.strip_suffix("_no")) else {
        return false;
    };
    !mid.is_empty() && mid.bytes().all(|b| b.is_ascii_digit())
}

fn is_diverging_call(
    callee: &Expr,
    is_new: bool,
    scopes: &[BTreeMap<String, BindingKind>],
) -> bool {
    if is_new {
        return false;
    }
    let shadowed = |name: &str| scopes.iter().any(|s| s.contains_key(name));
    match callee {
        Expr::Ident(name) => !shadowed(name) && is_bigint_no_helper(name),
        Expr::Member(obj, member) => {
            let Expr::Ident(root) = obj.as_ref() else {
                return false;
            };
            root == "__rt"
                && !shadowed(root)
                && matches!(
                    RtSymbol::from_name(member),
                    Some(RtSymbol::Shim(ShimHelper::JsAbort | ShimHelper::AllocError))
                )
        }
        _ => false,
    }
}

fn is_known_non_abi_call(callee: &Expr) -> bool {
    match callee {
        Expr::Member(obj, _) => {
            matches!(obj.as_ref(), Expr::Ident(id) if id == "__rt" || id == "console")
        }
        Expr::Ident(id) => id.starts_with("$__mires_"),
        _ => false,
    }
}

fn is_pure_non_clobbering_call(
    callee: &Expr,
    is_new: bool,
    scopes: &[BTreeMap<String, BindingKind>],
) -> bool {
    let shadowed = |name: &str| scopes.iter().any(|s| s.contains_key(name));
    match callee {
        Expr::Ident(name) => {
            if shadowed(name) {
                return false;
            }
            if is_new {
                TypedArrayKind::from_ctor_name(name).is_some()
                    || matches!(
                        name.as_str(),
                        "Array"
                            | "ArrayBuffer"
                            | "DataView"
                            | "Uint8ClampedArray"
                            | "BigInt64Array"
                            | "BigUint64Array"
                            | "Map"
                            | "Set"
                            | "Error"
                            | "TypeError"
                            | "RangeError"
                    )
            } else {
                I64Helper::from_name(name).is_some_and(I64Helper::is_pure)
                    || matches!(
                        name.as_str(),
                        "BigInt"
                            | "Number"
                            | "String"
                            | "Boolean"
                            | "Array"
                            | "Object"
                            | "isNaN"
                            | "isFinite"
                    )
            }
        }
        Expr::Member(obj, member) if !is_new => {
            if let Expr::Ident(root) = obj.as_ref() {
                if !shadowed(root) {
                    match root.as_str() {
                        "Math" => return true,
                        "Number" => {
                            return matches!(
                                member.as_str(),
                                "isNaN" | "isFinite" | "isInteger" | "isSafeInteger"
                            );
                        }
                        "BigInt" => {
                            return matches!(member.as_str(), "asIntN" | "asUintN");
                        }
                        "String" => {
                            return matches!(member.as_str(), "fromCharCode" | "fromCodePoint");
                        }
                        "Array" => return matches!(member.as_str(), "isArray" | "of"),
                        "Object" => {
                            return matches!(
                                member.as_str(),
                                "is" | "keys" | "values" | "entries" | "create" | "assign"
                            );
                        }
                        "Reflect" => {
                            return matches!(member.as_str(), "get" | "set" | "has");
                        }
                        "__rt" => return is_pure_leaf_rt_helper(member),
                        _ => {}
                    }
                }
            }
            // Non-callback built-in methods on JS strings, arrays, typed arrays, DataView, Map/Set.
            matches!(
                member.as_str(),
                "charCodeAt"
                    | "codePointAt"
                    | "slice"
                    | "subarray"
                    | "set"
                    | "fill"
                    | "indexOf"
                    | "lastIndexOf"
                    | "includes"
                    | "startsWith"
                    | "endsWith"
                    | "concat"
                    | "repeat"
                    | "push"
                    | "pop"
                    | "shift"
                    | "unshift"
                    | "copyWithin"
                    | "reverse"
                    | "at"
                    | "get"
                    | "has"
                    | "delete"
                    | "clear"
                    | "add"
                    | "getInt8"
                    | "getUint8"
                    | "getInt16"
                    | "getUint16"
                    | "getInt32"
                    | "getUint32"
                    | "getFloat32"
                    | "getFloat64"
                    | "getBigInt64"
                    | "getBigUint64"
                    | "setInt8"
                    | "setUint8"
                    | "setInt16"
                    | "setUint16"
                    | "setInt32"
                    | "setUint32"
                    | "setFloat32"
                    | "setFloat64"
                    | "setBigInt64"
                    | "setBigUint64"
            )
        }
        Expr::Arrow(_, ArrowBody::Expr(body)) if !is_new => {
            expr_is_pure_non_clobbering(body, scopes)
        }
        _ => false,
    }
}

/// Returns `true` when an expression (e.g. the body of an inline pure IIFE arrow) contains no
/// calls that could clobber flat-ABI spill registers or `i64_pair` scratch globals.
fn expr_is_pure_non_clobbering(expr: &Expr, scopes: &[BTreeMap<String, BindingKind>]) -> bool {
    match expr {
        Expr::Num(_)
        | Expr::BigInt(_)
        | Expr::Str(_)
        | Expr::Bool(_)
        | Expr::Undefined
        | Expr::Null
        | Expr::Ident(_) => true,
        Expr::Unary(_, inner) | Expr::Member(inner, _) => {
            expr_is_pure_non_clobbering(inner, scopes)
        }
        Expr::Binary(_, a, b) | Expr::Index(a, b) => {
            expr_is_pure_non_clobbering(a, scopes) && expr_is_pure_non_clobbering(b, scopes)
        }
        Expr::Cond(c, t, f) => {
            expr_is_pure_non_clobbering(c, scopes)
                && expr_is_pure_non_clobbering(t, scopes)
                && expr_is_pure_non_clobbering(f, scopes)
        }
        Expr::Array(items) => items.iter().all(|e| {
            e.as_value()
                .is_some_and(|v| expr_is_pure_non_clobbering(v, scopes))
        }),
        Expr::Seq(items) => items.iter().all(|e| expr_is_pure_non_clobbering(e, scopes)),
        Expr::Object(fields) => fields
            .iter()
            .all(|(_, v)| expr_is_pure_non_clobbering(v, scopes)),
        Expr::Call(callee, args) => {
            (is_diverging_call(callee, false, scopes)
                || is_pure_non_clobbering_call(callee, false, scopes))
                && args.iter().all(|a| {
                    a.as_value()
                        .is_some_and(|v| expr_is_pure_non_clobbering(v, scopes))
                })
        }
        Expr::New(callee, args) => {
            is_pure_non_clobbering_call(callee, true, scopes)
                && args.iter().all(|a| {
                    a.as_value()
                        .is_some_and(|v| expr_is_pure_non_clobbering(v, scopes))
                })
        }
        Expr::Arrow(_, _) => true,
        Expr::Assign(_, _) | Expr::CompoundAssign(_, _, _) | Expr::Raw(_) => false,
    }
}

/// Leaf `__rt.*` runtime helpers guaranteed never to invoke user Rust/JS callbacks or mutate
/// `$__mires_i64_*` / `$r1..$rN` scratch registers.
///
/// Delegates to [`ShimHelper::is_scratch_safe_leaf`], the single exhaustive runtime-registry
/// classification verified in lockstep against `runtime/shim.js`.
fn is_pure_leaf_rt_helper(member: &str) -> bool {
    ShimHelper::from_name(member).is_some_and(ShimHelper::is_scratch_safe_leaf)
}

// =============================================================================================
// Hoisted-temp helper predicates, escape pruning, and guard-implication logic
// =============================================================================================

fn is_slice_prop_name(prop: &str) -> bool {
    matches!(
        prop,
        "buf"
            | "off"
            | "len"
            | mires_jsast::ptr::BUF
            | mires_jsast::ptr::OFF
            | mires_jsast::ptr::LEN
    )
}

fn exact_nonneg_u32_expr(expr: &Expr) -> Option<u32> {
    let Expr::Num(n) = expr else {
        return None;
    };
    if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= f64::from(u32::MAX) {
        Some(*n as u32)
    } else {
        None
    }
}

fn extract_prop_source(expr: &Expr) -> Option<(String, HoistedPropKey)> {
    match expr {
        Expr::Member(obj, prop) => match obj.as_ref() {
            Expr::Ident(base) => Some((base.clone(), HoistedPropKey::Named(prop.clone()))),
            _ => None,
        },
        Expr::Index(obj, key) => {
            let Expr::Ident(base) = obj.as_ref() else {
                return None;
            };
            if let Expr::Str(prop) = key.as_ref() {
                return Some((base.clone(), HoistedPropKey::Named(prop.clone())));
            }
            exact_nonneg_u32_expr(key).map(|k| (base.clone(), HoistedPropKey::ConstIndex(k)))
        }
        Expr::Cond(_, then_e, else_e)
            if matches!(else_e.as_ref(), Expr::Undefined | Expr::Num(_)) =>
        {
            extract_prop_source(then_e)
        }
        _ => None,
    }
}

fn clear_dirty_counter_writeback(
    counters: &mut BTreeMap<String, CounterState>,
    local_values: &BTreeMap<String, Expr>,
    object: &Expr,
    prop_str: &str,
    rhs: &Expr,
) {
    let Expr::Ident(obj) = object else {
        return;
    };
    for (c_name, counter) in counters.iter_mut() {
        if counter.obj != *obj || counter.prop != prop_str {
            continue;
        }
        let matches_counter = matches!(rhs, Expr::Ident(val) if val == c_name)
            || local_values.get(c_name).is_some_and(|v| v == rhs);
        if matches_counter {
            counter.dirty = false;
        }
    }
}

fn is_simple_local_value_rhs(expr: &Expr, dst: &str) -> bool {
    fn check(expr: &Expr, dst: &str, budget: &mut usize) -> bool {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        match expr {
            Expr::Num(n) => !n.is_nan(),
            Expr::BigInt(_) | Expr::Bool(_) | Expr::Str(_) | Expr::Null | Expr::Undefined => true,
            Expr::Ident(id) => id != dst,
            Expr::Unary(UnOp::Not | UnOp::Neg | UnOp::Pos | UnOp::BitNot | UnOp::TypeOf, inner) => {
                check(inner, dst, budget)
            }
            Expr::Binary(op, l, r) if !matches!(op, BinOp::Instanceof) => {
                check(l, dst, budget) && check(r, dst, budget)
            }
            Expr::Member(obj, _) => check(obj, dst, budget),
            Expr::Index(obj, key) => check(obj, dst, budget) && check(key, dst, budget),
            Expr::Cond(c, t, e) => {
                check(c, dst, budget) && check(t, dst, budget) && check(e, dst, budget)
            }
            _ => false,
        }
    }
    let mut budget = 16;
    check(expr, dst, &mut budget)
}

fn expr_has_nan(expr: &Expr) -> bool {
    struct NanScan {
        hit: bool,
    }
    impl Visit for NanScan {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.hit {
                return;
            }
            if let Expr::Num(n) = expr {
                if n.is_nan() {
                    self.hit = true;
                    return;
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = NanScan { hit: false };
    scan.visit_expr(expr);
    scan.hit
}

fn expr_reads_prop(expr: &Expr, prop: &str) -> bool {
    struct PropScan<'a> {
        prop: &'a str,
        hit: bool,
    }
    impl Visit for PropScan<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.hit || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::Member(_, p) if p == self.prop => {
                    self.hit = true;
                    return;
                }
                Expr::Index(_, key)
                    if matches!(key.as_ref(), Expr::Str(p) if p == self.prop)
                        || !matches!(key.as_ref(), Expr::Str(_) | Expr::Num(_)) =>
                {
                    self.hit = true;
                    return;
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = PropScan { prop, hit: false };
    scan.visit_expr(expr);
    scan.hit
}

fn expr_has_index(expr: &Expr) -> bool {
    struct IdxScan {
        hit: bool,
    }
    impl Visit for IdxScan {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.hit || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            if matches!(expr, Expr::Index(..)) {
                self.hit = true;
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = IdxScan { hit: false };
    scan.visit_expr(expr);
    scan.hit
}

fn expr_reads_mutable_member_or_index(expr: &Expr, fresh_objs: &BTreeSet<String>) -> bool {
    struct Scan<'a> {
        fresh_objs: &'a BTreeSet<String>,
        hit: bool,
    }
    impl Visit for Scan<'_> {
        fn visit_expr(&mut self, expr: &Expr) {
            if self.hit || matches!(expr, Expr::Arrow(..)) {
                return;
            }
            match expr {
                Expr::Member(obj, _) => {
                    if !matches!(obj.as_ref(), Expr::Ident(id) if self.fresh_objs.contains(id)) {
                        self.hit = true;
                        return;
                    }
                }
                Expr::Index(..) => {
                    self.hit = true;
                    return;
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = Scan {
        fresh_objs,
        hit: false,
    };
    scan.visit_expr(expr);
    scan.hit
}

fn is_non_numeric_prop_name(prop: &str) -> bool {
    !prop.is_empty() && !prop.starts_with('-') && !prop.bytes().all(|b| b.is_ascii_digit())
}

fn is_provably_numeric_index_expr(expr: &Expr, proven_nums: &BTreeSet<String>) -> bool {
    match expr {
        Expr::Num(n) => n.is_finite(),
        Expr::Ident(id) => proven_nums.contains(id),
        Expr::Unary(UnOp::Neg | UnOp::Pos | UnOp::BitNot, _) => true,
        Expr::Binary(
            BinOp::Sub
            | BinOp::Mul
            | BinOp::Div
            | BinOp::Rem
            | BinOp::BitOr
            | BinOp::BitAnd
            | BinOp::BitXor
            | BinOp::Shl
            | BinOp::Shr
            | BinOp::UShr,
            _,
            _,
        ) => true,
        Expr::Binary(BinOp::Add, l, r) => {
            is_provably_numeric_index_expr(l, proven_nums)
                && is_provably_numeric_index_expr(r, proven_nums)
        }
        Expr::Cond(_, t, e) => {
            is_provably_numeric_index_expr(t, proven_nums)
                && is_provably_numeric_index_expr(e, proven_nums)
        }
        Expr::Call(callee, _) => is_pure_math_callee(callee),
        _ => false,
    }
}

fn is_known_buf_array_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Ident(id) => {
            id.starts_with("$hb_")
                || id.starts_with("$hc_")
                || id.starts_with("$hz_")
                || id.starts_with("$cp_db_")
                || id.starts_with("$cp_sb_")
                || id.ends_with("$buf")
        }
        Expr::Member(_, prop) => prop == "buf" || prop == mires_jsast::ptr::BUF,
        Expr::Index(_, key) => {
            matches!(key.as_ref(), Expr::Str(p) if p == "buf" || p == mires_jsast::ptr::BUF)
        }
        _ => false,
    }
}

fn is_fresh_buf_expr(expr: &Expr, fresh_bufs: &BTreeSet<String>) -> bool {
    match expr {
        Expr::Ident(id) => fresh_bufs.contains(id),
        Expr::Member(obj, prop) if prop == "buf" || prop == mires_jsast::ptr::BUF => {
            matches!(obj.as_ref(), Expr::Ident(id) if fresh_bufs.contains(id))
        }
        Expr::Index(obj, key) if matches!(key.as_ref(), Expr::Str(p) if p == "buf" || p == mires_jsast::ptr::BUF) =>
        {
            matches!(obj.as_ref(), Expr::Ident(id) if fresh_bufs.contains(id))
        }
        _ => false,
    }
}

fn is_fresh_alloc_rt_helper(helper: ShimHelper) -> bool {
    matches!(
        helper,
        ShimHelper::Sfp
            | ShimHelper::BstrBytes
            | ShimHelper::BstrBytesConst
            | ShimHelper::UnwindowSlice
            | ShimHelper::Scale
            | ShimHelper::ScaleScalar
            | ShimHelper::Unscale
            | ShimHelper::UnscaleScalar
            | ShimHelper::UnscalePodScalar
            | ShimHelper::NvWithCapU8
            | ShimHelper::NvWithCapI8
            | ShimHelper::NvWithCapU16
            | ShimHelper::NvWithCapI16
            | ShimHelper::NvWithCapU32
            | ShimHelper::NvWithCapI32
            | ShimHelper::NvWithCapF32
            | ShimHelper::NvWithCapF64
            | ShimHelper::NvWithCapArr
            | ShimHelper::NvZeroedU8
            | ShimHelper::NvZeroedI8
            | ShimHelper::NvZeroedU16
            | ShimHelper::NvZeroedI16
            | ShimHelper::NvZeroedU32
            | ShimHelper::NvZeroedI32
            | ShimHelper::NvZeroedF32
            | ShimHelper::NvZeroedF64
            | ShimHelper::NvZeroedArr
            | ShimHelper::NvZeroedArrP
            | ShimHelper::NvZeroedArrFn
            | ShimHelper::NvZeroedArrFnP
    )
}

fn is_fresh_unaliased_rhs(expr: &Expr) -> bool {
    match expr {
        Expr::Object(_) | Expr::Array(_) | Expr::New(..) => true,
        Expr::Call(callee, _) => match callee.as_ref() {
            Expr::Ident(n) => n
                .strip_prefix("$rt_")
                .and_then(ShimHelper::from_name)
                .is_some_and(is_fresh_alloc_rt_helper),
            _ => rt_shim_member(callee).is_some_and(is_fresh_alloc_rt_helper),
        },
        _ => false,
    }
}

fn is_fresh_vec_with_fresh_buf_rhs(expr: &Expr) -> bool {
    match expr {
        Expr::Call(callee, _) => rt_shim_member(callee).is_some_and(|h| {
            matches!(
                h,
                ShimHelper::NvWithCapU8
                    | ShimHelper::NvWithCapI8
                    | ShimHelper::NvWithCapU16
                    | ShimHelper::NvWithCapI16
                    | ShimHelper::NvWithCapU32
                    | ShimHelper::NvWithCapI32
                    | ShimHelper::NvWithCapF32
                    | ShimHelper::NvWithCapF64
                    | ShimHelper::NvWithCapArr
                    | ShimHelper::NvZeroedU8
                    | ShimHelper::NvZeroedI8
                    | ShimHelper::NvZeroedU16
                    | ShimHelper::NvZeroedI16
                    | ShimHelper::NvZeroedU32
                    | ShimHelper::NvZeroedI32
                    | ShimHelper::NvZeroedF32
                    | ShimHelper::NvZeroedF64
                    | ShimHelper::NvZeroedArr
                    | ShimHelper::NvZeroedArrP
                    | ShimHelper::NvZeroedArrFn
                    | ShimHelper::NvZeroedArrFnP
            )
        }),
        Expr::Object(entries) => entries.iter().any(|(k, v)| {
            k == "buf"
                && match v {
                    Expr::Array(_) | Expr::New(..) => true,
                    Expr::Call(callee, _) => rt_shim_member(callee).is_some_and(|h| {
                        matches!(
                            h,
                            ShimHelper::NvEa
                                | ShimHelper::NvEt
                                | ShimHelper::TAllocArr
                                | ShimHelper::ArrRepeat
                        )
                    }),
                    _ => false,
                }
        }),
        _ => false,
    }
}

fn is_nv_buf_realloc_helper(helper: ShimHelper) -> bool {
    matches!(
        helper,
        ShimHelper::NvGrowOneArr
            | ShimHelper::NvGrowU8
            | ShimHelper::NvGrowI8
            | ShimHelper::NvGrowU16
            | ShimHelper::NvGrowI16
            | ShimHelper::NvGrowU32
            | ShimHelper::NvGrowI32
            | ShimHelper::NvGrowF32
            | ShimHelper::NvGrowF64
            | ShimHelper::NvReserveArr
            | ShimHelper::NvReserveU8
            | ShimHelper::NvReserveI8
            | ShimHelper::NvReserveU16
            | ShimHelper::NvReserveI16
            | ShimHelper::NvReserveU32
            | ShimHelper::NvReserveI32
            | ShimHelper::NvReserveF32
            | ShimHelper::NvReserveF64
    )
}

fn is_array_element_mutator_call(callee: &Expr) -> bool {
    matches!(
        callee,
        Expr::Member(_, member)
            if matches!(
                member.as_str(),
                "set"
                    | "fill"
                    | "copyWithin"
                    | "reverse"
                    | "setInt8"
                    | "setUint8"
                    | "setInt16"
                    | "setUint16"
                    | "setInt32"
                    | "setUint32"
                    | "setFloat32"
                    | "setFloat64"
                    | "setBigInt64"
                    | "setBigUint64"
            )
    )
}

fn is_allowed_counter_call_for_verify(
    callee: &Expr,
    is_new: bool,
    scopes: &[BTreeMap<String, BindingKind>],
) -> bool {
    if is_new {
        return false;
    }
    let shadowed = |name: &str| scopes.iter().any(|s| s.contains_key(name));
    match callee {
        Expr::Ident(name) => {
            !shadowed(name)
                && (I64Helper::from_name(name).is_some()
                    || matches!(
                        name.as_str(),
                        "Number" | "BigInt" | "Boolean" | "isNaN" | "isFinite"
                    ))
        }
        Expr::Member(obj, member) => {
            let Expr::Ident(root) = obj.as_ref() else {
                return false;
            };
            if shadowed(root) {
                return false;
            }
            match root.as_str() {
                "Math" => true,
                "String" => matches!(member.as_str(), "fromCharCode" | "fromCodePoint"),
                "Number" => matches!(
                    member.as_str(),
                    "isNaN" | "isFinite" | "isInteger" | "isSafeInteger"
                ),
                "BigInt" => matches!(member.as_str(), "asIntN" | "asUintN"),
                "ArrayBuffer" => member == "isView",
                "Array" => member == "isArray",
                "Object" => member == "is",
                "__rt" => ShimHelper::from_name(member) == Some(ShimHelper::BstrChar),
                _ => false,
            }
        }
        _ => false,
    }
}

/// Recognizes a proven native read-only collection method guard:
/// `obj.get === Map.prototype.get`, `obj.has === Map.prototype.has`, or
/// `obj.has === Set.prototype.has` (either operand order, or negated `!==`).
fn extract_native_collection_method_guard(
    expr: &Expr,
    is_shadowed: &impl Fn(&str) -> bool,
) -> Option<(String, &'static str)> {
    let (lhs, rhs) = match expr {
        Expr::Binary(BinOp::StrictEq, l, r) => (l.as_ref(), r.as_ref()),
        Expr::Unary(UnOp::Not, inner) => match inner.as_ref() {
            Expr::Binary(BinOp::StrictNe, l, r) => (l.as_ref(), r.as_ref()),
            _ => return None,
        },
        _ => return None,
    };
    let match_pair = |cand: &Expr, proto: &Expr| -> Option<(String, &'static str)> {
        let Expr::Member(obj, method) = cand else {
            return None;
        };
        let Expr::Ident(obj_name) = obj.as_ref() else {
            return None;
        };
        let Expr::Member(proto_obj, proto_method) = proto else {
            return None;
        };
        let Expr::Member(ctor_obj, proto_prop) = proto_obj.as_ref() else {
            return None;
        };
        if proto_prop != "prototype" || method != proto_method {
            return None;
        }
        let Expr::Ident(ctor_name) = ctor_obj.as_ref() else {
            return None;
        };
        if is_shadowed(ctor_name) {
            return None;
        }
        match (ctor_name.as_str(), method.as_str()) {
            ("Map", "get") => Some((obj_name.clone(), "get")),
            ("Map" | "Set", "has") => Some((obj_name.clone(), "has")),
            _ => None,
        }
    };
    match_pair(lhs, rhs).or_else(|| match_pair(rhs, lhs))
}

fn is_non_staling_hoisted_call(
    callee: &Expr,
    is_new: bool,
    scopes: &[BTreeMap<String, BindingKind>],
    readonly_callees: Option<&BTreeSet<JsName>>,
    native_methods: &BTreeSet<(String, &'static str)>,
) -> bool {
    let shadowed = |name: &str| scopes.iter().any(|s| s.contains_key(name));
    match callee {
        Expr::Ident(name) => {
            if shadowed(name) {
                return false;
            }
            if is_new {
                TypedArrayKind::from_ctor_name(name).is_some()
                    || matches!(
                        name.as_str(),
                        "Array"
                            | "ArrayBuffer"
                            | "DataView"
                            | "Uint8ClampedArray"
                            | "BigInt64Array"
                            | "BigUint64Array"
                            | "Map"
                            | "Set"
                            | "Error"
                            | "TypeError"
                            | "RangeError"
                    )
            } else {
                I64Helper::from_name(name).is_some()
                    || matches!(
                        name.as_str(),
                        "BigInt"
                            | "Number"
                            | "String"
                            | "Boolean"
                            | "Array"
                            | "Object"
                            | "isNaN"
                            | "isFinite"
                    )
                    || readonly_callees.is_some_and(|ro| ro.contains(name.as_str()))
            }
        }
        Expr::Member(obj, member) if !is_new => {
            if let Expr::Ident(root) = obj.as_ref() {
                if !shadowed(root) {
                    match root.as_str() {
                        "Math" => return true,
                        "Number" => {
                            return matches!(
                                member.as_str(),
                                "isNaN" | "isFinite" | "isInteger" | "isSafeInteger"
                            );
                        }
                        "BigInt" => return matches!(member.as_str(), "asIntN" | "asUintN"),
                        "String" => {
                            return matches!(member.as_str(), "fromCharCode" | "fromCodePoint");
                        }
                        "Array" => return matches!(member.as_str(), "isArray" | "of"),
                        "ArrayBuffer" => return member == "isView",
                        "Object" => {
                            return matches!(
                                member.as_str(),
                                "is" | "keys" | "values" | "entries" | "create"
                            );
                        }
                        "Reflect" => return matches!(member.as_str(), "get" | "has"),
                        "__rt" => {
                            return ShimHelper::from_name(member).is_some_and(|h| {
                                matches!(
                                    h,
                                    ShimHelper::Unwindow
                                        | ShimHelper::ArrayRef
                                        | ShimHelper::ResolveFnAddr
                                ) || (h.is_callable()
                                    && !h.effects().writes_heap()
                                    && !h.effects().diverges())
                            });
                        }
                        _ => {}
                    }
                }
                if native_methods
                    .iter()
                    .any(|(obj, m)| obj == root && *m == member.as_str())
                {
                    return true;
                }
            }
            matches!(
                member.as_str(),
                "charCodeAt"
                    | "codePointAt"
                    | "slice"
                    | "subarray"
                    | "indexOf"
                    | "lastIndexOf"
                    | "includes"
                    | "startsWith"
                    | "endsWith"
                    | "concat"
                    | "repeat"
                    | "at"
                    | "getInt8"
                    | "getUint8"
                    | "getInt16"
                    | "getUint16"
                    | "getInt32"
                    | "getUint32"
                    | "getFloat32"
                    | "getFloat64"
                    | "getBigInt64"
                    | "getBigUint64"
            )
        }
        _ => false,
    }
}

fn prune_fresh_escapes_expr(expr: &Expr, hoisted: &mut LiveHoisted, try_depth: usize) {
    if hoisted.fresh_objs.is_empty() && hoisted.fresh_bufs.is_empty() {
        return;
    }
    struct Pruner<'a> {
        hoisted: &'a mut LiveHoisted,
        try_depth: usize,
    }
    impl Visit for Pruner<'_> {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if !matches!(stmt, Stmt::FunctionDecl { .. }) {
                jsast::walk_stmt(self, stmt);
            }
        }
        fn visit_assign_target(&mut self, target: &AssignTarget) {
            match target {
                AssignTarget::Ident(_) => {}
                AssignTarget::Member { object, prop } => {
                    if let Expr::Ident(id) = object.as_ref() {
                        if prop.as_str() == "buf" {
                            self.hoisted.fresh_bufs.remove(id);
                        }
                        return;
                    }
                    self.visit_expr(object);
                }
                AssignTarget::Index(object, key) => {
                    if let (Expr::Ident(id), Expr::Str(prop)) = (object.as_ref(), key.as_ref()) {
                        if prop == "buf" {
                            self.hoisted.fresh_bufs.remove(id);
                        }
                        return;
                    }
                    if matches!(object.as_ref(), Expr::Member(inner, p) if p == "buf" && matches!(inner.as_ref(), Expr::Ident(_)))
                    {
                        self.visit_expr(key);
                        return;
                    }
                    self.visit_expr(object);
                    self.visit_expr(key);
                }
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if self.hoisted.fresh_objs.is_empty() && self.hoisted.fresh_bufs.is_empty() {
                return;
            }
            match expr {
                Expr::Arrow(..) => {}
                Expr::Ident(id) => {
                    self.hoisted.escape_ident(id);
                }
                Expr::Member(inner, prop) => {
                    if prop == "length"
                        && matches!(
                            inner.as_ref(),
                            Expr::Member(b, p) if p == "buf" && matches!(b.as_ref(), Expr::Ident(_))
                        )
                    {
                        return;
                    }
                    if let Expr::Ident(id) = inner.as_ref() {
                        if prop == "buf" || prop == mires_jsast::ptr::BUF {
                            self.hoisted.fresh_bufs.remove(id);
                        }
                        return;
                    }
                    self.visit_expr(inner);
                }
                Expr::Index(inner, key) => {
                    if matches!(
                        inner.as_ref(),
                        Expr::Member(b, p) if p == "buf" && matches!(b.as_ref(), Expr::Ident(_))
                    ) {
                        self.visit_expr(key);
                        return;
                    }
                    if let (Expr::Ident(id), Expr::Str(prop)) = (inner.as_ref(), key.as_ref()) {
                        if prop == "buf" || prop == mires_jsast::ptr::BUF {
                            self.hoisted.fresh_bufs.remove(id);
                        }
                        return;
                    }
                    self.visit_expr(inner);
                    self.visit_expr(key);
                }
                Expr::Unary(UnOp::TypeOf, inner) if matches!(inner.as_ref(), Expr::Ident(_)) => {}
                Expr::Binary(BinOp::StrictEq | BinOp::StrictNe, l, r) => {
                    if !matches!(l.as_ref(), Expr::Ident(_)) {
                        self.visit_expr(l);
                    }
                    if !matches!(r.as_ref(), Expr::Ident(_)) {
                        self.visit_expr(r);
                    }
                }
                Expr::Call(callee, args) => {
                    prune_fresh_escapes_for_call(callee, args, false, self.try_depth, self.hoisted);
                }
                Expr::New(callee, args) => {
                    prune_fresh_escapes_for_call(callee, args, true, self.try_depth, self.hoisted);
                }
                _ => walk_expr(self, expr),
            }
        }
    }
    Pruner { hoisted, try_depth }.visit_expr(expr);
}

fn prune_fresh_escapes_for_call(
    callee: &Expr,
    args: &[ArgOrElem],
    is_new: bool,
    try_depth: usize,
    hoisted: &mut LiveHoisted,
) {
    if hoisted.fresh_objs.is_empty() && hoisted.fresh_bufs.is_empty() {
        return;
    }
    if !is_new && try_depth == 0 && is_panic_callee(callee) {
        return;
    }
    let shim = (!is_new).then(|| rt_shim_member(callee)).flatten();
    if let Some(h) = shim {
        if is_nv_buf_realloc_helper(h) {
            for arg in args.iter().skip(1) {
                prune_fresh_escapes_expr(arg.expr(), hoisted, try_depth);
            }
            return;
        }
        if h == ShimHelper::NvBoxTrackSlot {
            if let Some(first) = args.first() {
                if !is_fresh_buf_expr(first.expr(), &hoisted.fresh_bufs) {
                    prune_fresh_escapes_expr(first.expr(), hoisted, try_depth);
                }
            }
            for arg in args.iter().skip(1) {
                prune_fresh_escapes_expr(arg.expr(), hoisted, try_depth);
            }
            return;
        }
    }
    if !is_new {
        if let Expr::Member(obj, member) = callee {
            if !is_array_element_mutator_call(callee)
                && !matches!(
                    member.as_str(),
                    "slice" | "subarray" | "at" | "indexOf" | "includes"
                )
            {
                prune_fresh_escapes_expr(obj, hoisted, try_depth);
            }
        } else {
            prune_fresh_escapes_expr(callee, hoisted, try_depth);
        }
    }
    for arg in args {
        prune_fresh_escapes_expr(arg.expr(), hoisted, try_depth);
    }
}

fn flatten_and_conjuncts(expr: &Expr) -> Vec<Expr> {
    let mut out = Vec::new();
    fn rec(e: &Expr, out: &mut Vec<Expr>) {
        match e {
            Expr::Binary(BinOp::And, l, r) => {
                rec(l, out);
                rec(r, out);
            }
            _ => out.push(e.clone()),
        }
    }
    rec(expr, &mut out);
    out
}

fn subst_expr_one_step_budget(
    expr: &Expr,
    local_vals: &BTreeMap<String, Expr>,
    budget: &mut usize,
) -> Expr {
    if local_vals.is_empty() || *budget == 0 {
        return expr.clone();
    }
    *budget -= 1;
    match expr {
        Expr::Ident(id) => local_vals.get(id).cloned().unwrap_or_else(|| expr.clone()),
        Expr::Unary(op, inner) => Expr::Unary(
            *op,
            Box::new(subst_expr_one_step_budget(inner, local_vals, budget)),
        ),
        Expr::Binary(op, l, r) => Expr::Binary(
            *op,
            Box::new(subst_expr_one_step_budget(l, local_vals, budget)),
            Box::new(subst_expr_one_step_budget(r, local_vals, budget)),
        ),
        Expr::Member(obj, prop) => Expr::Member(
            Box::new(subst_expr_one_step_budget(obj, local_vals, budget)),
            prop.clone(),
        ),
        Expr::Index(obj, key) => Expr::Index(
            Box::new(subst_expr_one_step_budget(obj, local_vals, budget)),
            Box::new(subst_expr_one_step_budget(key, local_vals, budget)),
        ),
        Expr::Cond(c, t, e) => Expr::Cond(
            Box::new(subst_expr_one_step_budget(c, local_vals, budget)),
            Box::new(subst_expr_one_step_budget(t, local_vals, budget)),
            Box::new(subst_expr_one_step_budget(e, local_vals, budget)),
        ),
        _ => expr.clone(),
    }
}

fn subst_expr_one_step(expr: &Expr, local_vals: &BTreeMap<String, Expr>) -> Expr {
    let mut budget = 64;
    subst_expr_one_step_budget(expr, local_vals, &mut budget)
}

fn normalize_bool_expr(expr: &Expr) -> Expr {
    match expr {
        Expr::Unary(UnOp::Not, inner) => match inner.as_ref() {
            Expr::Unary(UnOp::Not, nested) => normalize_bool_expr(nested),
            Expr::Binary(BinOp::And, l, r) => Expr::Binary(
                BinOp::Or,
                Box::new(normalize_bool_expr(&Expr::Unary(UnOp::Not, l.clone()))),
                Box::new(normalize_bool_expr(&Expr::Unary(UnOp::Not, r.clone()))),
            ),
            Expr::Binary(BinOp::Or, l, r) => Expr::Binary(
                BinOp::And,
                Box::new(normalize_bool_expr(&Expr::Unary(UnOp::Not, l.clone()))),
                Box::new(normalize_bool_expr(&Expr::Unary(UnOp::Not, r.clone()))),
            ),
            Expr::Binary(op, l, r) => {
                let flipped = match op {
                    BinOp::Lt => Some(BinOp::Ge),
                    BinOp::Le => Some(BinOp::Gt),
                    BinOp::Gt => Some(BinOp::Le),
                    BinOp::Ge => Some(BinOp::Lt),
                    BinOp::StrictEq => Some(BinOp::StrictNe),
                    BinOp::StrictNe => Some(BinOp::StrictEq),
                    BinOp::Eq => Some(BinOp::Ne),
                    BinOp::Ne => Some(BinOp::Eq),
                    _ => None,
                };
                match flipped {
                    Some(new_op) => {
                        normalize_bool_expr(&Expr::Binary(new_op, l.clone(), r.clone()))
                    }
                    None => Expr::Unary(UnOp::Not, Box::new(normalize_bool_expr(inner))),
                }
            }
            _ => Expr::Unary(UnOp::Not, Box::new(normalize_bool_expr(inner))),
        },
        Expr::Binary(BinOp::Gt, l, r) => Expr::Binary(
            BinOp::Lt,
            Box::new(normalize_bool_expr(r)),
            Box::new(normalize_bool_expr(l)),
        ),
        Expr::Binary(BinOp::Ge, l, r) => Expr::Binary(
            BinOp::Le,
            Box::new(normalize_bool_expr(r)),
            Box::new(normalize_bool_expr(l)),
        ),
        Expr::Binary(op, l, r) => Expr::Binary(
            *op,
            Box::new(normalize_bool_expr(l)),
            Box::new(normalize_bool_expr(r)),
        ),
        _ => expr.clone(),
    }
}

fn norm_expr_equiv(a: &Expr, b: &Expr) -> bool {
    if a == b {
        return true;
    }
    match (a, b) {
        (
            Expr::Binary(op1 @ (BinOp::StrictEq | BinOp::StrictNe | BinOp::Eq | BinOp::Ne), l1, r1),
            Expr::Binary(op2, l2, r2),
        ) if op1 == op2 => {
            (norm_expr_equiv(l1, l2) && norm_expr_equiv(r1, r2))
                || (norm_expr_equiv(l1, r2) && norm_expr_equiv(r1, l2))
        }
        _ => false,
    }
}

fn numeric_bound_implies(cond: &Expr, guard: &Expr) -> bool {
    // Normalized `cond` is `Num(m) < X` (`strict = true`) or `Num(m) <= X` (`strict = false`).
    let (m, strict_c, x) = match cond {
        Expr::Binary(BinOp::Lt, l, r) => match l.as_ref() {
            Expr::Num(m) if m.is_finite() => (*m, true, r.as_ref()),
            _ => return false,
        },
        Expr::Binary(BinOp::Le, l, r) => match l.as_ref() {
            Expr::Num(m) if m.is_finite() => (*m, false, r.as_ref()),
            _ => return false,
        },
        _ => return false,
    };
    match guard {
        Expr::Binary(BinOp::Lt, gl, gr) => {
            match gl.as_ref() {
                Expr::Num(k) if k.is_finite() && norm_expr_equiv(x, gr) => {
                    return if strict_c { m >= *k } else { m > *k };
                }
                _ => {}
            }
            // `(B - A) > m` (m >= 0) or `(B - A) >= m` (m > 0) implies `A < B`.
            if let Expr::Binary(BinOp::Sub, b, a) = x {
                if norm_expr_equiv(a, gl) && norm_expr_equiv(b, gr) {
                    return if strict_c { m >= 0.0 } else { m > 0.0 };
                }
            }
            false
        }
        Expr::Binary(BinOp::Le, gl, gr) => {
            matches!(gl.as_ref(), Expr::Num(k) if k.is_finite() && norm_expr_equiv(x, gr) && m >= *k)
        }
        Expr::Binary(BinOp::StrictNe | BinOp::Ne, gl, gr) => {
            let check_ne = |num_e: &Expr, other: &Expr| -> bool {
                matches!(
                    num_e,
                    Expr::Num(k)
                        if k.is_finite()
                            && norm_expr_equiv(x, other)
                            && if strict_c { m >= *k } else { m > *k }
                )
            };
            if check_ne(gl, gr) || check_ne(gr, gl) {
                return true;
            }
            if let Expr::Binary(BinOp::Sub, b, a) = x {
                if (norm_expr_equiv(a, gl) && norm_expr_equiv(b, gr))
                    || (norm_expr_equiv(a, gr) && norm_expr_equiv(b, gl))
                {
                    return if strict_c { m >= 0.0 } else { m > 0.0 };
                }
            }
            false
        }
        Expr::Ident(_) => norm_expr_equiv(x, guard) && if strict_c { m >= 0.0 } else { m > 0.0 },
        _ => false,
    }
}

fn subst_expr_bounded(expr: &Expr, local_vals: &BTreeMap<String, Expr>, max_steps: usize) -> Expr {
    let mut cur = expr.clone();
    let mut budget = 256;
    for _ in 0..max_steps {
        if budget == 0 {
            break;
        }
        let next = subst_expr_one_step_budget(&cur, local_vals, &mut budget);
        if next == cur {
            break;
        }
        cur = next;
    }
    cur
}

fn expr_equiv_under_local_vals(
    a: &Expr,
    b: &Expr,
    local_vals: &BTreeMap<String, Expr>,
    depth: usize,
) -> bool {
    if norm_expr_equiv(a, b) {
        return true;
    }
    match (a, b) {
        (
            Expr::Binary(op1 @ (BinOp::StrictEq | BinOp::StrictNe | BinOp::Eq | BinOp::Ne), l1, r1),
            Expr::Binary(op2, l2, r2),
        ) if op1 == op2 => {
            (expr_equiv_under_local_vals(l1, l2, local_vals, depth)
                && expr_equiv_under_local_vals(r1, r2, local_vals, depth))
                || (expr_equiv_under_local_vals(l1, r2, local_vals, depth)
                    && expr_equiv_under_local_vals(r1, l2, local_vals, depth))
        }
        (Expr::Binary(op1, l1, r1), Expr::Binary(op2, l2, r2)) if op1 == op2 => {
            expr_equiv_under_local_vals(l1, l2, local_vals, depth)
                && expr_equiv_under_local_vals(r1, r2, local_vals, depth)
        }
        (Expr::Unary(op1, x1), Expr::Unary(op2, x2)) if op1 == op2 => {
            expr_equiv_under_local_vals(x1, x2, local_vals, depth)
        }
        (Expr::Member(o1, p1), Expr::Member(o2, p2)) if p1 == p2 => {
            expr_equiv_under_local_vals(o1, o2, local_vals, depth)
        }
        (Expr::Index(o1, k1), Expr::Index(o2, k2)) => {
            expr_equiv_under_local_vals(o1, o2, local_vals, depth)
                && expr_equiv_under_local_vals(k1, k2, local_vals, depth)
        }
        _ => {
            if depth == 0 || local_vals.is_empty() {
                return false;
            }
            if let Expr::Ident(id) = a {
                if let Some(rhs) = local_vals.get(id) {
                    let nrhs = normalize_bool_expr(rhs);
                    if expr_equiv_under_local_vals(&nrhs, b, local_vals, depth - 1) {
                        return true;
                    }
                }
            }
            if let Expr::Ident(id) = b {
                if let Some(rhs) = local_vals.get(id) {
                    let nrhs = normalize_bool_expr(rhs);
                    if expr_equiv_under_local_vals(a, &nrhs, local_vals, depth - 1) {
                        return true;
                    }
                }
            }
            false
        }
    }
}

fn single_expr_implies_guard(norm_c: &Expr, norm_g: &Expr) -> bool {
    if norm_expr_equiv(norm_c, norm_g) || numeric_bound_implies(norm_c, norm_g) {
        return true;
    }
    if let Expr::Binary(BinOp::And, g1, g2) = norm_g {
        return single_expr_implies_guard(norm_c, g1) && single_expr_implies_guard(norm_c, g2);
    }
    if let Expr::Binary(BinOp::Or, g1, g2) = norm_g {
        return single_expr_implies_guard(norm_c, g1) || single_expr_implies_guard(norm_c, g2);
    }
    if let Expr::Binary(BinOp::And, c1, c2) = norm_c {
        return single_expr_implies_guard(c1, norm_g) || single_expr_implies_guard(c2, norm_g);
    }
    false
}

fn cond_implies_single_guard(
    cond: &Expr,
    guard: &Expr,
    local_vals: &BTreeMap<String, Expr>,
) -> bool {
    if let Expr::Binary(BinOp::Or, g1, g2) = guard {
        return cond_implies_single_guard(cond, g1, local_vals)
            || cond_implies_single_guard(cond, g2, local_vals);
    }
    let norm_c = normalize_bool_expr(cond);
    let norm_g = normalize_bool_expr(guard);
    if single_expr_implies_guard(&norm_c, &norm_g) {
        return true;
    }
    if local_vals.is_empty() {
        return false;
    }
    if expr_equiv_under_local_vals(&norm_c, &norm_g, local_vals, 8) {
        return true;
    }
    let subst_c1 = normalize_bool_expr(&subst_expr_one_step(cond, local_vals));
    if single_expr_implies_guard(&subst_c1, &norm_g) {
        return true;
    }
    let subst_g1 = normalize_bool_expr(&subst_expr_one_step(guard, local_vals));
    if single_expr_implies_guard(&norm_c, &subst_g1)
        || single_expr_implies_guard(&subst_c1, &subst_g1)
    {
        return true;
    }
    let subst_cn = normalize_bool_expr(&subst_expr_bounded(cond, local_vals, 12));
    let subst_gn = normalize_bool_expr(&subst_expr_bounded(guard, local_vals, 12));
    single_expr_implies_guard(&subst_cn, &subst_gn)
        || single_expr_implies_guard(&subst_cn, &norm_g)
        || single_expr_implies_guard(&norm_c, &subst_gn)
}

// =============================================================================================
// Part A: `regalloc2`-style independent local-coalescing live-range interference verifier
// =============================================================================================

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct SlotId(u32);

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct OrigId(u32);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SlotOwner {
    /// Lattice bottom: no participating original has written this slot on any reaching path.
    Uninit,
    /// Every reaching path that wrote this slot most recently wrote `OrigId`.
    Holds(OrigId),
    /// Lattice top: two distinct originals can reach this program point in the same slot.
    Conflict,
}

impl SlotOwner {
    #[inline]
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Uninit, x) | (x, Self::Uninit) => x,
            (Self::Holds(a), Self::Holds(b)) if a == b => Self::Holds(a),
            _ => Self::Conflict,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum SlotState {
    Unreachable,
    Reachable(Vec<SlotOwner>),
}

impl SlotState {
    fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Unreachable, Self::Unreachable) => Self::Unreachable,
            (Self::Unreachable, Self::Reachable(s)) | (Self::Reachable(s), Self::Unreachable) => {
                Self::Reachable(s.clone())
            }
            (Self::Reachable(a), Self::Reachable(b)) => {
                let merged = a.iter().zip(b.iter()).map(|(&x, &y)| x.join(y)).collect();
                Self::Reachable(merged)
            }
        }
    }
}

#[derive(Clone, Debug)]
enum CoalesceControlKind {
    Loop {
        label: Option<String>,
        continue_states: Vec<SlotState>,
    },
    Switch,
    LabeledBlock {
        label: String,
    },
}

#[derive(Clone, Debug)]
struct CoalesceControlFrame {
    kind: CoalesceControlKind,
    break_states: Vec<SlotState>,
}

impl CoalesceControlFrame {
    fn loop_(label: Option<String>) -> Self {
        Self {
            kind: CoalesceControlKind::Loop {
                label,
                continue_states: Vec::new(),
            },
            break_states: Vec::new(),
        }
    }

    fn switch() -> Self {
        Self {
            kind: CoalesceControlKind::Switch,
            break_states: Vec::new(),
        }
    }

    fn labeled_block(label: String) -> Self {
        Self {
            kind: CoalesceControlKind::LabeledBlock { label },
            break_states: Vec::new(),
        }
    }

    fn label(&self) -> Option<&str> {
        match &self.kind {
            CoalesceControlKind::Loop { label, .. } => label.as_deref(),
            CoalesceControlKind::Switch => None,
            CoalesceControlKind::LabeledBlock { label } => Some(label.as_str()),
        }
    }

    fn accepts_unlabeled_break(&self) -> bool {
        matches!(
            self.kind,
            CoalesceControlKind::Loop { .. } | CoalesceControlKind::Switch
        )
    }

    fn continue_states_mut(&mut self) -> Option<&mut Vec<SlotState>> {
        match &mut self.kind {
            CoalesceControlKind::Loop {
                continue_states, ..
            } => Some(continue_states),
            CoalesceControlKind::Switch | CoalesceControlKind::LabeledBlock { .. } => None,
        }
    }
}

struct CoalesceVerifier<'a> {
    orig_map: BTreeMap<&'a str, (OrigId, SlotId)>,
    orig_names: Vec<&'a str>,
    slot_names: Vec<&'a str>,
    shadow_scopes: Vec<BTreeSet<String>>,
    controls: Vec<CoalesceControlFrame>,
    catch_stack: Vec<SlotState>,
    errors: Vec<AstVerifyError>,
    emit_errors: bool,
}

impl<'a> CoalesceVerifier<'a> {
    fn record_error(&mut self, err: AstVerifyError) {
        if self.emit_errors && !self.errors.contains(&err) {
            self.errors.push(err);
        }
    }

    fn is_shadowed(&self, name: &str) -> bool {
        self.shadow_scopes.iter().any(|s| s.contains(name))
    }

    fn join_catch(&mut self, state: &SlotState) {
        if let Some(catch_accum) = self.catch_stack.last_mut() {
            *catch_accum = catch_accum.join(state);
        }
    }

    fn check_read(&mut self, name: &str, state: &SlotState) {
        if self.is_shadowed(name) {
            return;
        }
        let Some(&(orig_id, slot_id)) = self.orig_map.get(name) else {
            return;
        };
        let SlotState::Reachable(slots) = state else {
            return;
        };
        match slots[slot_id.0 as usize] {
            SlotOwner::Uninit => {}
            SlotOwner::Holds(cur) if cur == orig_id => {}
            SlotOwner::Holds(other) => {
                self.record_error(AstVerifyError::CoalesceInterference {
                    orig: self.orig_names[orig_id.0 as usize].to_owned(),
                    slot: self.slot_names[slot_id.0 as usize].to_owned(),
                    clobbered_by: Some(self.orig_names[other.0 as usize].to_owned()),
                });
            }
            SlotOwner::Conflict => {
                self.record_error(AstVerifyError::CoalesceInterference {
                    orig: self.orig_names[orig_id.0 as usize].to_owned(),
                    slot: self.slot_names[slot_id.0 as usize].to_owned(),
                    clobbered_by: None,
                });
            }
        }
    }

    fn apply_write(&mut self, name: &str, state: &mut SlotState) {
        if self.is_shadowed(name) {
            return;
        }
        let Some(&(orig_id, slot_id)) = self.orig_map.get(name) else {
            return;
        };
        if !self.catch_stack.is_empty() {
            self.join_catch(state);
        }
        if let SlotState::Reachable(slots) = state {
            slots[slot_id.0 as usize] = SlotOwner::Holds(orig_id);
        }
        if !self.catch_stack.is_empty() {
            self.join_catch(state);
        }
    }

    fn check_nested_closure_captures(
        &mut self,
        params: &[String],
        body_stmts: Option<&[Stmt]>,
        body_expr: Option<&Expr>,
    ) {
        struct CaptureScan<'a, 'b> {
            verifier: &'b mut CoalesceVerifier<'a>,
            local_shadows: Vec<BTreeSet<String>>,
        }
        impl CaptureScan<'_, '_> {
            fn shadowed(&self, name: &str) -> bool {
                self.verifier.is_shadowed(name)
                    || self.local_shadows.iter().any(|s| s.contains(name))
            }
            fn check_ident(&mut self, name: &str) {
                if self.shadowed(name) {
                    return;
                }
                if let Some(&(orig_id, slot_id)) = self.verifier.orig_map.get(name) {
                    self.verifier
                        .record_error(AstVerifyError::CoalesceInterference {
                            orig: self.verifier.orig_names[orig_id.0 as usize].to_owned(),
                            slot: self.verifier.slot_names[slot_id.0 as usize].to_owned(),
                            clobbered_by: None,
                        });
                }
            }
        }
        impl Visit for CaptureScan<'_, '_> {
            fn visit_stmt(&mut self, stmt: &Stmt) {
                match stmt {
                    Stmt::Let(n, init) => {
                        if let Some(e) = init {
                            self.visit_expr(e);
                        }
                        if let Some(scope) = self.local_shadows.last_mut() {
                            scope.insert(n.clone());
                        }
                    }
                    Stmt::Lets(decls) => {
                        for (n, init) in decls {
                            if let Some(e) = init {
                                self.visit_expr(e);
                            }
                            if let Some(scope) = self.local_shadows.last_mut() {
                                scope.insert(n.clone());
                            }
                        }
                    }
                    Stmt::Const(n, init) => {
                        self.visit_expr(init);
                        if let Some(scope) = self.local_shadows.last_mut() {
                            scope.insert(n.clone());
                        }
                    }
                    Stmt::TryCatch {
                        body,
                        binding,
                        handler,
                    } => {
                        self.local_shadows.push(BTreeSet::new());
                        self.visit_stmts(body);
                        self.local_shadows.pop();
                        let mut catch_scope = BTreeSet::new();
                        catch_scope.insert(binding.clone());
                        self.local_shadows.push(catch_scope);
                        self.visit_stmts(handler);
                        self.local_shadows.pop();
                    }
                    Stmt::FunctionDecl { name, params, body } => {
                        if let Some(scope) = self.local_shadows.last_mut() {
                            scope.insert(name.clone());
                        }
                        let mut fn_scope: BTreeSet<String> = params.iter().cloned().collect();
                        fn_scope.insert(name.clone());
                        self.local_shadows.push(fn_scope);
                        self.visit_stmts(body);
                        self.local_shadows.pop();
                    }
                    Stmt::Block(stmts) | Stmt::LoopForever(stmts) => {
                        self.local_shadows.push(BTreeSet::new());
                        self.visit_stmts(stmts);
                        self.local_shadows.pop();
                    }
                    Stmt::While(cond, stmts) => {
                        self.visit_expr(cond);
                        self.local_shadows.push(BTreeSet::new());
                        self.visit_stmts(stmts);
                        self.local_shadows.pop();
                    }
                    Stmt::If(test, then_b, else_b) => {
                        self.visit_expr(test);
                        self.local_shadows.push(BTreeSet::new());
                        self.visit_stmts(then_b);
                        self.local_shadows.pop();
                        if let Some(eb) = else_b {
                            self.local_shadows.push(BTreeSet::new());
                            self.visit_stmts(eb);
                            self.local_shadows.pop();
                        }
                    }
                    Stmt::Switch(disc, cases) => {
                        self.visit_expr(disc);
                        self.local_shadows.push(BTreeSet::new());
                        for case in cases {
                            for t in case.tests() {
                                self.visit_expr(t);
                            }
                            self.visit_stmts(case.body());
                        }
                        self.local_shadows.pop();
                    }
                    _ => jsast::walk_stmt(self, stmt),
                }
            }
            fn visit_assign_target(&mut self, target: &AssignTarget) {
                if let AssignTarget::Ident(n) = target {
                    self.check_ident(n);
                } else {
                    walk_assign_target(self, target);
                }
            }
            fn visit_expr(&mut self, expr: &Expr) {
                match expr {
                    Expr::Ident(n) => self.check_ident(n),
                    Expr::Arrow(params, body) => {
                        let scope: BTreeSet<String> = params.iter().cloned().collect();
                        self.local_shadows.push(scope);
                        match body {
                            ArrowBody::Expr(e) => self.visit_expr(e),
                            ArrowBody::Block(stmts) => self.visit_stmts(stmts),
                        }
                        self.local_shadows.pop();
                    }
                    _ => walk_expr(self, expr),
                }
            }
        }
        let initial_scope: BTreeSet<String> = params.iter().cloned().collect();
        let mut scan = CaptureScan {
            verifier: self,
            local_shadows: vec![initial_scope],
        };
        if let Some(stmts) = body_stmts {
            scan.visit_stmts(stmts);
        }
        if let Some(expr) = body_expr {
            scan.visit_expr(expr);
        }
    }

    fn check_stmts(&mut self, stmts: &[Stmt], state: &mut SlotState) {
        for stmt in stmts {
            self.check_stmt(stmt, state);
        }
    }

    fn check_scoped_block(&mut self, stmts: &[Stmt], state: &mut SlotState) {
        self.shadow_scopes.push(BTreeSet::new());
        self.check_stmts(stmts, state);
        self.shadow_scopes.pop();
    }

    fn check_stmt(&mut self, stmt: &Stmt, state: &mut SlotState) {
        match stmt {
            Stmt::ExprStmt(expr) => {
                self.check_expr(expr, state);
            }
            Stmt::Let(name, init) => {
                if let Some(e) = init {
                    self.check_expr(e, state);
                }
                if let Some(scope) = self.shadow_scopes.last_mut() {
                    scope.insert(name.clone());
                } else if init.is_some() {
                    self.apply_write(name, state);
                }
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    if let Some(e) = init {
                        self.check_expr(e, state);
                    }
                    if let Some(scope) = self.shadow_scopes.last_mut() {
                        scope.insert(name.clone());
                    } else if init.is_some() {
                        self.apply_write(name, state);
                    }
                }
            }
            Stmt::Const(name, init) => {
                self.check_expr(init, state);
                if let Some(scope) = self.shadow_scopes.last_mut() {
                    scope.insert(name.clone());
                } else {
                    self.apply_write(name, state);
                }
            }
            Stmt::Return(expr) => {
                if let Some(e) = expr {
                    self.check_expr(e, state);
                }
                *state = SlotState::Unreachable;
            }
            Stmt::Throw(expr) => {
                self.check_expr(expr, state);
                self.join_catch(state);
                *state = SlotState::Unreachable;
            }
            Stmt::If(test, then_body, else_body) => {
                self.check_expr(test, state);
                let mut then_state = state.clone();
                let mut else_state = state.clone();
                self.check_scoped_block(then_body, &mut then_state);
                if let Some(eb) = else_body {
                    self.check_scoped_block(eb, &mut else_state);
                }
                *state = then_state.join(&else_state);
            }
            Stmt::Switch(disc, cases) => {
                self.check_switch(disc, cases, state);
            }
            Stmt::Labeled(label, inner) => {
                self.check_labeled(label, inner, state);
            }
            Stmt::LoopForever(body) => {
                self.check_loop(None, None, body, state);
            }
            Stmt::While(cond, body) => {
                self.check_loop(None, Some(cond), body, state);
            }
            Stmt::Break(label) => {
                self.record_break(label.as_deref(), state);
                *state = SlotState::Unreachable;
            }
            Stmt::Continue(label) => {
                self.record_continue(label.as_deref(), state);
                *state = SlotState::Unreachable;
            }
            Stmt::TryCatch {
                body,
                binding,
                handler,
            } => {
                self.catch_stack.push(state.clone());
                let mut try_state = state.clone();
                self.check_scoped_block(body, &mut try_state);
                let catch_accum = self
                    .catch_stack
                    .pop()
                    .expect("balanced coalesce catch stack");
                let mut catch_state = catch_accum.join(&try_state);
                let mut catch_scope = BTreeSet::new();
                catch_scope.insert(binding.clone());
                self.shadow_scopes.push(catch_scope);
                self.check_stmts(handler, &mut catch_state);
                self.shadow_scopes.pop();
                *state = try_state.join(&catch_state);
            }
            Stmt::FunctionDecl { name, params, body } => {
                if let Some(scope) = self.shadow_scopes.last_mut() {
                    scope.insert(name.clone());
                }
                let mut fn_params = params.clone();
                fn_params.push(name.clone());
                self.check_nested_closure_captures(&fn_params, Some(body), None);
            }
            Stmt::Block(stmts) => {
                self.check_scoped_block(stmts, state);
            }
            Stmt::Import { .. } | Stmt::Comment(_) | Stmt::Loc(_) => {}
        }
    }

    fn check_switch(&mut self, disc: &Expr, cases: &[SwitchCase], state: &mut SlotState) {
        self.check_expr(disc, state);
        let mut test_state = state.clone();
        self.controls.push(CoalesceControlFrame::switch());
        self.shadow_scopes.push(BTreeSet::new());
        let mut has_default = false;
        let mut fallthrough = SlotState::Unreachable;
        for case in cases {
            if case.is_default() {
                has_default = true;
            }
            for test in case.tests() {
                self.check_expr(test, &mut test_state);
            }
            let mut cur = test_state.join(&fallthrough);
            self.check_stmts(case.body(), &mut cur);
            fallthrough = cur;
        }
        self.shadow_scopes.pop();
        let frame = self
            .controls
            .pop()
            .expect("balanced coalesce control stack");
        let mut out = fallthrough;
        if !has_default {
            out = out.join(&test_state);
        }
        for bs in &frame.break_states {
            out = out.join(bs);
        }
        *state = out;
    }

    fn check_labeled(&mut self, label: &str, inner: &Stmt, state: &mut SlotState) {
        match inner {
            Stmt::LoopForever(body) => self.check_loop(Some(label), None, body, state),
            Stmt::While(cond, body) => self.check_loop(Some(label), Some(cond), body, state),
            _ => {
                let frame = if is_labeled_loop(inner) {
                    CoalesceControlFrame::loop_(Some(label.to_owned()))
                } else {
                    CoalesceControlFrame::labeled_block(label.to_owned())
                };
                self.controls.push(frame);
                self.check_stmt(inner, state);
                let frame = self
                    .controls
                    .pop()
                    .expect("balanced coalesce control stack");
                for bs in &frame.break_states {
                    *state = state.join(bs);
                }
            }
        }
    }

    fn check_loop(
        &mut self,
        label: Option<&str>,
        cond: Option<&Expr>,
        body: &[Stmt],
        state: &mut SlotState,
    ) {
        let pre_loop = state.clone();
        let saved_emit = self.emit_errors;
        let saved_errors_len = self.errors.len();
        let saved_catch_top = self.catch_stack.last().cloned();

        // Tentative iteration 0 with `saved_emit`: 1-pass O(AST) fast path when converged.
        let mut body_state = pre_loop.clone();
        let cond_exit = if let Some(cond_expr) = cond {
            self.check_expr(cond_expr, &mut body_state);
            Some(body_state.clone())
        } else {
            None
        };
        self.controls
            .push(CoalesceControlFrame::loop_(label.map(ToOwned::to_owned)));
        self.check_scoped_block(body, &mut body_state);
        let frame = self
            .controls
            .pop()
            .expect("balanced coalesce control stack");
        let mut next_header = pre_loop.join(&body_state);
        if let CoalesceControlKind::Loop {
            continue_states, ..
        } = &frame.kind
        {
            for cs in continue_states {
                next_header = next_header.join(cs);
            }
        }
        if next_header == pre_loop {
            let mut exit_state = cond_exit.unwrap_or(SlotState::Unreachable);
            for bs in &frame.break_states {
                exit_state = exit_state.join(bs);
            }
            *state = exit_state;
            return;
        }

        // Fixed-point iteration: every slot is an independent 2-height lattice
        // (`Uninit -> Holds(v) -> Conflict`), so convergence is guaranteed within 3 iterations.
        self.errors.truncate(saved_errors_len);
        self.emit_errors = false;
        let mut header_state = next_header;
        for _ in 1..4 {
            if let (Some(slot), Some(saved)) =
                (self.catch_stack.last_mut(), saved_catch_top.as_ref())
            {
                *slot = saved.clone();
            }
            let mut iter_state = header_state.clone();
            if let Some(cond_expr) = cond {
                self.check_expr(cond_expr, &mut iter_state);
            }
            self.controls
                .push(CoalesceControlFrame::loop_(label.map(ToOwned::to_owned)));
            self.check_scoped_block(body, &mut iter_state);
            let frame = self
                .controls
                .pop()
                .expect("balanced coalesce control stack");
            let mut iter_next = pre_loop.join(&iter_state);
            if let CoalesceControlKind::Loop {
                continue_states, ..
            } = &frame.kind
            {
                for cs in continue_states {
                    iter_next = iter_next.join(cs);
                }
            }
            if iter_next == header_state {
                break;
            }
            header_state = iter_next;
        }

        // Final verifying pass with converged header state.
        self.emit_errors = saved_emit;
        if let (Some(slot), Some(saved)) = (self.catch_stack.last_mut(), saved_catch_top.as_ref()) {
            *slot = saved.clone();
        }
        let mut body_state = header_state;
        let cond_exit = if let Some(cond_expr) = cond {
            self.check_expr(cond_expr, &mut body_state);
            Some(body_state.clone())
        } else {
            None
        };
        self.controls
            .push(CoalesceControlFrame::loop_(label.map(ToOwned::to_owned)));
        self.check_scoped_block(body, &mut body_state);
        let frame = self
            .controls
            .pop()
            .expect("balanced coalesce control stack");
        let mut exit_state = cond_exit.unwrap_or(SlotState::Unreachable);
        for bs in &frame.break_states {
            exit_state = exit_state.join(bs);
        }
        *state = exit_state;
    }

    fn record_break(&mut self, label: Option<&str>, state: &SlotState) {
        let target = match label {
            None => self
                .controls
                .iter_mut()
                .rev()
                .find(|f| f.accepts_unlabeled_break()),
            Some(lbl) => self
                .controls
                .iter_mut()
                .rev()
                .find(|f| f.label() == Some(lbl)),
        };
        if let Some(frame) = target {
            frame.break_states.push(state.clone());
        }
    }

    fn record_continue(&mut self, label: Option<&str>, state: &SlotState) {
        let target = match label {
            None => self
                .controls
                .iter_mut()
                .rev()
                .find_map(CoalesceControlFrame::continue_states_mut),
            Some(lbl) => self
                .controls
                .iter_mut()
                .rev()
                .find(|f| f.label() == Some(lbl))
                .and_then(CoalesceControlFrame::continue_states_mut),
        };
        if let Some(continue_states) = target {
            continue_states.push(state.clone());
        }
    }

    fn check_assign_target_subexprs(&mut self, target: &AssignTarget, state: &mut SlotState) {
        match target {
            AssignTarget::Ident(_) => {}
            AssignTarget::Member { object, .. } => self.check_expr(object, state),
            AssignTarget::Index(object, key) => {
                self.check_expr(object, state);
                self.check_expr(key, state);
            }
        }
    }

    fn check_expr(&mut self, expr: &Expr, state: &mut SlotState) {
        match expr {
            Expr::Num(_)
            | Expr::BigInt(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Undefined
            | Expr::Null
            | Expr::Raw(_) => {}
            Expr::Ident(name) => {
                self.check_read(name, state);
            }
            Expr::Member(obj, _) => {
                self.check_expr(obj, state);
                self.join_catch(state);
            }
            Expr::Index(obj, idx) => {
                self.check_expr(obj, state);
                self.check_expr(idx, state);
                self.join_catch(state);
            }
            Expr::Unary(_, inner) => {
                self.check_expr(inner, state);
            }
            Expr::Binary(op, lhs, rhs) => {
                self.check_expr(lhs, state);
                if matches!(op, BinOp::And | BinOp::Or) {
                    let mut rhs_state = state.clone();
                    self.check_expr(rhs, &mut rhs_state);
                    *state = state.join(&rhs_state);
                } else {
                    self.check_expr(rhs, state);
                }
            }
            Expr::Cond(test, cons, alt) => {
                self.check_expr(test, state);
                let mut cons_state = state.clone();
                let mut alt_state = state.clone();
                self.check_expr(cons, &mut cons_state);
                self.check_expr(alt, &mut alt_state);
                *state = cons_state.join(&alt_state);
            }
            Expr::Assign(lhs, rhs) => {
                if let AssignTarget::Ident(name) = lhs {
                    self.check_expr(rhs, state);
                    self.apply_write(name, state);
                } else {
                    // JS strict left-to-right evaluation order: LHS target subexprs before RHS.
                    self.check_assign_target_subexprs(lhs, state);
                    self.check_expr(rhs, state);
                    self.join_catch(state);
                }
            }
            Expr::CompoundAssign(op, lhs, rhs) => {
                if let AssignTarget::Ident(name) = lhs {
                    self.check_read(name, state);
                    if matches!(op, CompoundOp::And | CompoundOp::Or) {
                        let mut rhs_state = state.clone();
                        self.check_expr(rhs, &mut rhs_state);
                        self.apply_write(name, &mut rhs_state);
                        *state = state.join(&rhs_state);
                    } else {
                        self.check_expr(rhs, state);
                        self.apply_write(name, state);
                    }
                } else {
                    self.check_assign_target_subexprs(lhs, state);
                    self.check_expr(rhs, state);
                    self.join_catch(state);
                }
            }
            Expr::Object(fields) => {
                for (_, val) in fields {
                    self.check_expr(val, state);
                }
            }
            Expr::Array(items) => {
                for item in items {
                    self.check_expr(item.expr(), state);
                }
            }
            Expr::Seq(items) => {
                for item in items {
                    self.check_expr(item, state);
                }
            }
            Expr::Arrow(params, body) => match body {
                ArrowBody::Expr(e) => self.check_nested_closure_captures(params, None, Some(e)),
                ArrowBody::Block(stmts) => {
                    self.check_nested_closure_captures(params, Some(stmts), None);
                }
            },
            Expr::Call(callee, args) | Expr::New(callee, args) => {
                self.check_expr(callee, state);
                for arg in args {
                    self.check_expr(arg.expr(), state);
                }
                self.join_catch(state);
            }
        }
    }
}

/// Independently verifies a local-coalescing `rename` map against `stmts` (the function body or
/// post-prefix statement list) and `params` using a forward symbolic dataflow analysis modeled on
/// Cranelift's `regalloc2` checker.
///
/// Tracks only physical slots that receive `>= 2` distinct original locals (each original `v`
/// mapped to `rename.get(v).unwrap_or(v)`). Returns `Ok(())` in O(1) when zero slots receive
/// multiple locals.
pub(crate) fn verify_coalesce_renames(
    stmts: &[Stmt],
    params: &[String],
    rename: &HashMap<String, String>,
) -> Result<(), Vec<AstVerifyError>> {
    if rename.is_empty() {
        return Ok(());
    }
    let mut slot_members: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (orig, target) in rename {
        let orig_s = orig.as_str();
        let target_s = target.as_str();
        slot_members.entry(target_s).or_default().insert(orig_s);
        let canonical_slot = rename.get(target_s).map_or(target_s, String::as_str);
        slot_members
            .entry(canonical_slot)
            .or_default()
            .insert(target_s);
    }
    slot_members.retain(|_, members| members.len() >= 2);
    if slot_members.is_empty() {
        return Ok(());
    }

    let mut slot_names: Vec<&str> = Vec::with_capacity(slot_members.len());
    let mut orig_names: Vec<&str> = Vec::new();
    let mut orig_map: BTreeMap<&str, (OrigId, SlotId)> = BTreeMap::new();
    for (slot_name, members) in slot_members {
        let slot_id = SlotId(slot_names.len() as u32);
        slot_names.push(slot_name);
        for orig_name in members {
            let orig_id = OrigId(orig_names.len() as u32);
            orig_names.push(orig_name);
            orig_map.insert(orig_name, (orig_id, slot_id));
        }
    }

    let mut entry_slots = vec![SlotOwner::Uninit; slot_names.len()];
    for p in params {
        if let Some(&(orig_id, slot_id)) = orig_map.get(p.as_str()) {
            let slot = &mut entry_slots[slot_id.0 as usize];
            *slot = slot.join(SlotOwner::Holds(orig_id));
        }
    }
    let mut state = SlotState::Reachable(entry_slots);
    let mut verifier = CoalesceVerifier {
        orig_map,
        orig_names,
        slot_names,
        shadow_scopes: Vec::new(),
        controls: Vec::new(),
        catch_stack: Vec::new(),
        errors: Vec::new(),
        emit_errors: true,
    };
    verifier.check_stmts(stmts, &mut state);
    if verifier.errors.is_empty() {
        Ok(())
    } else {
        Err(verifier.errors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_jsast::jsast;

    fn verify(stmt: &Stmt) -> Result<(), Vec<AstVerifyError>> {
        verify_decl(stmt, &VerifyConfig::default())
    }

    #[test]
    fn accepts_valid_lowered_function_with_shadowing_labels_and_scratch_capture() {
        let decl = jsast::function(
            "valid_fn",
            vec!["a".to_owned(), "b".to_owned()],
            vec![
                jsast::let_uninit("$t0"),
                jsast::let_uninit("$t1"),
                jsast::const_("k", jsast::num(1.0)),
                Stmt::Block(vec![
                    // Shadowing outer `const k` with an inner `let k` is legal JS.
                    jsast::let_("k", jsast::num(2.0)),
                    jsast::assign_stmt(jsast::AssignTarget::ident("k"), jsast::num(3.0)),
                ]),
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("$t0"),
                    jsast::call(
                        jsast::id(HELPER_UDIV),
                        vec![
                            jsast::id("a"),
                            jsast::num(0.0),
                            jsast::id("b"),
                            jsast::num(0.0),
                        ],
                    ),
                ),
                jsast::assign_stmt(jsast::AssignTarget::ident("$t1"), jsast::id(HELPER_HI)),
                jsast::loop_forever(
                    "L0",
                    vec![
                        jsast::if_(
                            jsast::binary(BinOp::StrictEq, jsast::id("$t0"), jsast::num(0.0)),
                            vec![jsast::break_("L0")],
                        ),
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident("$t0"),
                            jsast::binary(BinOp::Sub, jsast::id("$t0"), jsast::num(1.0)),
                        ),
                        jsast::continue_("L0"),
                    ],
                ),
                jsast::ret(jsast::seq(vec![
                    jsast::assign(jsast::AssignTarget::ident("$r1"), jsast::id("$t1")),
                    jsast::id("$t0"),
                ])),
            ],
        );
        verify(&decl).expect("valid lowered function must verify");
    }

    #[test]
    fn rejects_duplicate_let_const_and_param_redeclaration() {
        let dup_let = jsast::function(
            "f",
            vec!["p".to_owned()],
            vec![
                jsast::let_("x", jsast::num(1.0)),
                jsast::const_("x", jsast::num(2.0)),
                jsast::let_("p", jsast::num(3.0)),
            ],
        );
        let errs = verify(&dup_let).expect_err("duplicate bindings must fail");
        assert!(errs
            .iter()
            .any(|e| matches!(e, AstVerifyError::DuplicateBinding { name, .. } if name == "x")));
        assert!(errs
            .iter()
            .any(|e| matches!(e, AstVerifyError::DuplicateBinding { name, .. } if name == "p")));
    }

    #[test]
    fn rejects_const_reassignment() {
        let decl = jsast::function(
            "f",
            vec![],
            vec![
                jsast::const_("c", jsast::num(1.0)),
                jsast::assign_stmt(jsast::AssignTarget::ident("c"), jsast::num(2.0)),
            ],
        );
        let errs = verify(&decl).expect_err("const reassignment must fail");
        assert_eq!(
            errs,
            vec![AstVerifyError::ConstReassignment {
                name: "c".to_owned()
            }]
        );
    }

    #[test]
    fn rejects_missing_and_invalid_break_continue_labels() {
        let decl = jsast::function(
            "f",
            vec![],
            vec![
                jsast::labeled(
                    "BLK",
                    Stmt::Block(vec![jsast::continue_("BLK"), jsast::break_("MISSING")]),
                ),
                Stmt::Break(None),
                Stmt::Continue(None),
            ],
        );
        let errs = verify(&decl).expect_err("invalid control-flow targets must fail");
        assert!(errs.contains(&AstVerifyError::InvalidContinue {
            label: Some("BLK".to_owned()),
        }));
        assert!(errs.contains(&AstVerifyError::UnknownLabel {
            kind: "break",
            label: "MISSING".to_owned(),
        }));
        assert!(errs.contains(&AstVerifyError::InvalidBreak { label: None }));
        assert!(errs.contains(&AstVerifyError::InvalidContinue { label: None }));
    }

    #[test]
    fn rejects_undeclared_compiler_temp_references() {
        let decl = jsast::function(
            "f",
            vec!["a".to_owned()],
            vec![jsast::ret(jsast::binary(
                BinOp::Add,
                jsast::id("a"),
                jsast::id("$t99"),
            ))],
        );
        let errs = verify(&decl).expect_err("undeclared $t99 must fail");
        assert_eq!(
            errs,
            vec![AstVerifyError::UndeclaredLocalTemp {
                name: "$t99".to_owned()
            }]
        );
    }

    #[test]
    fn rejects_i64_scratch_global_read_across_intervening_call_9eae874b_class() {
        // Exact commit 9eae874b bug #1: copy-propagating `$__mires_i64_hi` past an arbitrary call.
        let decl = jsast::function(
            "f",
            vec!["a".to_owned(), "b".to_owned()],
            vec![
                jsast::let_(
                    "lo",
                    jsast::call(
                        jsast::id(HELPER_UDIV),
                        vec![
                            jsast::id("a"),
                            jsast::num(0.0),
                            jsast::id("b"),
                            jsast::num(0.0),
                        ],
                    ),
                ),
                jsast::expr_stmt(jsast::call(jsast::id("arbitrary_user_fn"), vec![])),
                jsast::ret(jsast::binary(
                    BinOp::BitXor,
                    jsast::id("lo"),
                    jsast::id(HELPER_HI),
                )),
            ],
        );
        let errs = verify(&decl).expect_err("cross-call HELPER_HI read must fail");
        assert!(errs.iter().any(|e| matches!(
            e,
            AstVerifyError::CrossCallScratchGlobal { name, .. } if name == HELPER_HI
        )));
    }

    #[test]
    fn rejects_missing_fast_branch_scratch_write_9eae874b_class() {
        // Exact commit 9eae874b bug #2: fast branch omits `$__mires_i64_hi = ...` while slow
        // branch calls `$__mires_i64_udiv`, and downstream code reads `$__mires_i64_hi`.
        let decl = jsast::function(
            "f",
            vec!["a".to_owned(), "b".to_owned()],
            vec![
                jsast::let_uninit("lo"),
                jsast::if_else(
                    jsast::binary(BinOp::StrictEq, jsast::id("b"), jsast::num(1.0)),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("lo"),
                        jsast::id("a"),
                    )],
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("lo"),
                        jsast::call(
                            jsast::id(HELPER_UDIV),
                            vec![
                                jsast::id("a"),
                                jsast::num(0.0),
                                jsast::id("b"),
                                jsast::num(0.0),
                            ],
                        ),
                    )],
                ),
                jsast::ret(jsast::id(HELPER_HI)),
            ],
        );
        let errs = verify(&decl).expect_err("unwritten fast-branch HELPER_HI must fail");
        assert!(errs.iter().any(|e| matches!(
            e,
            AstVerifyError::CrossCallScratchGlobal { name, .. } if name == HELPER_HI
        )));
    }

    #[test]
    fn rejects_spill_register_clobbered_between_self_write_and_return_or_across_loop() {
        // Callee-side clobber: `$r1 = a; arbitrary_fn(); return b;`
        let callee_clobber = jsast::function(
            "callee_bad",
            vec!["a".to_owned(), "b".to_owned()],
            vec![
                jsast::assign_stmt(jsast::AssignTarget::ident("$r1"), jsast::id("a")),
                jsast::expr_stmt(jsast::call(jsast::id("arbitrary_fn"), vec![])),
                jsast::ret(jsast::id("b")),
            ],
        );
        let errs = verify(&callee_clobber).expect_err("clobbered return spill must fail");
        assert!(errs.iter().any(|e| matches!(
            e,
            AstVerifyError::CrossCallScratchGlobal { name, .. } if name == "$r1"
        )));

        // Loop-carried clobber: `$r1` produced before loop, clobbered inside loop, read again.
        let loop_clobber = jsast::function(
            "loop_bad",
            vec!["n".to_owned()],
            vec![
                jsast::let_("x", jsast::call(jsast::id("producer"), vec![])),
                jsast::while_(
                    jsast::binary(BinOp::Gt, jsast::id("n"), jsast::num(0.0)),
                    vec![
                        jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("$r1")])),
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident("n"),
                            jsast::binary(BinOp::Sub, jsast::id("n"), jsast::num(1.0)),
                        ),
                    ],
                ),
                jsast::ret(jsast::id("x")),
            ],
        );
        let loop_errs = verify(&loop_clobber).expect_err("loop-clobbered $r1 must fail");
        assert!(loop_errs.iter().any(|e| matches!(
            e,
            AstVerifyError::CrossCallScratchGlobal { name, .. } if name == "$r1"
        )));
    }

    #[test]
    fn allows_spill_reads_after_hoisted_bigint_guard_throw_helper() {
        let spills = [JsName::new("$r1".to_owned()), JsName::new("$r6".to_owned())];
        let cfg = VerifyConfig {
            spills: &spills,
            spills_exact: true,
            sentinel_err: None,
            known_globals: BTreeSet::new(),
        };
        // Matches ES2018 hoisted-BigInt unpacking of a primary `u64` return before reading
        // flat-ABI spill registers `$r1..$r6`: `v0 >> ($BI_ok ? $BI_32 : $BI_no())` never
        // returns from the `$BI_no()` arm because `$BI_no` unconditionally throws.
        for no_helper in ["$BI_no", "$BI$1_no"] {
            let decl = jsast::function(
                "hasher_write_str",
                vec!["h".to_owned()],
                vec![
                    jsast::let_(
                        "v0",
                        jsast::call(jsast::id("write_u8_flat"), vec![jsast::id("h")]),
                    ),
                    Stmt::ExprStmt(jsast::binary(
                        BinOp::BitOr,
                        jsast::call(
                            jsast::id("Number"),
                            vec![jsast::call(
                                jsast::member(jsast::id("BigInt"), "asIntN"),
                                vec![
                                    jsast::num(32.0),
                                    jsast::binary(
                                        BinOp::Shr,
                                        jsast::id("v0"),
                                        jsast::cond(
                                            jsast::id("$BI_ok"),
                                            jsast::id("$BI_32"),
                                            jsast::call(jsast::id(no_helper), Vec::new()),
                                        ),
                                    ),
                                ],
                            )],
                        ),
                        jsast::num(0.0),
                    )),
                    jsast::assign_stmt(
                        jsast::AssignTarget::member(jsast::id("h"), "v1"),
                        jsast::id("$r1"),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::member(jsast::id("h"), "len"),
                        jsast::id("$r6"),
                    ),
                ],
            );
            verify_decl(&decl, &cfg).unwrap_or_else(|e| {
                panic!("hoisted BigInt guard `{no_helper}()` must not clobber spills: {e:?}")
            });
        }

        // A real non-diverging call in a conditional arm MUST still be treated as clobbering.
        let real_call = jsast::function(
            "bad_cond_call",
            vec!["h".to_owned(), "ok".to_owned()],
            vec![
                jsast::let_(
                    "v0",
                    jsast::call(jsast::id("write_u8_flat"), vec![jsast::id("h")]),
                ),
                jsast::let_(
                    "x",
                    jsast::cond(
                        jsast::id("ok"),
                        jsast::id("v0"),
                        jsast::call(jsast::id("arbitrary_user_fn"), Vec::new()),
                    ),
                ),
                jsast::assign_stmt(
                    jsast::AssignTarget::member(jsast::id("h"), "v1"),
                    jsast::id("$r1"),
                ),
                jsast::ret(jsast::id("x")),
            ],
        );
        let errs =
            verify_decl(&real_call, &cfg).expect_err("real conditional call must clobber $r1");
        assert!(errs.iter().any(|e| matches!(
            e,
            AstVerifyError::CrossCallScratchGlobal { name, .. } if name == "$r1"
        )));

        // A lexically shadowed `$BI_no` must NOT be treated as the diverging BigInt helper.
        let shadowed = jsast::function(
            "shadowed_bi_no",
            vec!["h".to_owned(), "$BI_no".to_owned()],
            vec![
                jsast::let_(
                    "v0",
                    jsast::call(jsast::id("write_u8_flat"), vec![jsast::id("h")]),
                ),
                jsast::let_(
                    "x",
                    jsast::cond(
                        jsast::id("$BI_ok"),
                        jsast::id("v0"),
                        jsast::call(jsast::id("$BI_no"), Vec::new()),
                    ),
                ),
                jsast::assign_stmt(
                    jsast::AssignTarget::member(jsast::id("h"), "v1"),
                    jsast::id("$r1"),
                ),
                jsast::ret(jsast::id("x")),
            ],
        );
        let shadow_errs =
            verify_decl(&shadowed, &cfg).expect_err("shadowed $BI_no must clobber $r1");
        assert!(shadow_errs.iter().any(|e| matches!(
            e,
            AstVerifyError::CrossCallScratchGlobal { name, .. } if name == "$r1"
        )));
    }

    #[test]
    fn parse_disabled_passes_accepts_all_groups_and_normalizes_separators() {
        use crate::opt::pass_config::PassGroup;

        let joined = PassGroup::ALL
            .iter()
            .map(|group| group.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let parsed = PassGroup::parse_disabled_set(&joined);
        assert_eq!(parsed.len(), PassGroup::ALL.len());
        for &group in PassGroup::ALL {
            assert!(parsed.contains(&group), "missing pass {group:?}");
        }
        let mixed = PassGroup::parse_disabled_set("LOOP-OPT, post_opt  I64-PAIR");
        assert!(mixed.contains(&PassGroup::LoopOpt));
        assert!(mixed.contains(&PassGroup::PostOpt));
        assert!(mixed.contains(&PassGroup::I64Pair));
        assert!(!mixed.contains(&PassGroup::Sroa));
    }

    #[test]
    fn exact_spill_set_ignores_user_globals_named_dollar_r() {
        let spills = [JsName::new("$r1_1".to_owned())];
        let cfg = VerifyConfig {
            spills: &spills,
            spills_exact: true,
            sentinel_err: None,
            known_globals: BTreeSet::from(["$r1", "$r2", "$r1_1"]),
        };
        let ok_decl = jsast::function(
            "user_named_r1_and_r2",
            vec![],
            vec![
                jsast::let_("seed", jsast::id("$r1")),
                jsast::let_("v", jsast::call(jsast::id("$r2"), vec![jsast::id("seed")])),
                jsast::let_("out", jsast::id("$r1_1")),
                jsast::ret(Expr::Binary(
                    BinOp::Add,
                    Box::new(jsast::id("v")),
                    Box::new(jsast::id("out")),
                )),
            ],
        );
        verify_decl(&ok_decl, &cfg).expect("user $r1/$r2 must not be flagged as spills");

        let bad_decl = jsast::function(
            "unsafe_renamed_spill",
            vec![],
            vec![jsast::ret(jsast::id("$r1_1"))],
        );
        let errs = verify_decl(&bad_decl, &cfg).expect_err("renamed spill $r1_1 must be checked");
        assert!(errs.iter().any(|e| matches!(
            e,
            AstVerifyError::CrossCallScratchGlobal { name, .. } if name == "$r1_1"
        )));
    }

    #[test]
    fn i64_scratch_helper_tables_and_flow_scratch_invariants() {
        for (idx, scratch) in I64Scratch::ALL.into_iter().enumerate() {
            assert_eq!(scratch.index(), idx);
            assert_eq!(I64Scratch::from_name(scratch.name()), Some(scratch));
        }
        assert_eq!(I64Scratch::from_name("not_a_scratch"), None);

        assert_eq!(
            I64Helper::from_name(HELPER_BITS_TO_F64),
            Some(I64Helper::BitsToF64)
        );
        assert!(I64Helper::BitsToF64.is_pure());
        assert!(I64Helper::BitsToF64.produced_scratch().is_empty());
        assert_eq!(
            I64Helper::MulOvf.produced_scratch(),
            &[I64Scratch::Hi, I64Scratch::Ovf]
        );
        assert_eq!(
            I64Helper::UDivRem.produced_scratch(),
            &[I64Scratch::Hi, I64Scratch::RemLo, I64Scratch::RemHi]
        );

        let reachable = FlowScratch::default();
        assert_eq!(FlowScratch::Unreachable.join(&reachable), reachable);
        assert_eq!(reachable.join(&FlowScratch::Unreachable), reachable);
        assert_eq!(
            FlowScratch::Unreachable.join(&FlowScratch::Unreachable),
            FlowScratch::Unreachable
        );

        let mut sw = ControlFrame::switch();
        assert!(sw.accepts_unlabeled_break());
        assert!(sw.label().is_none());
        assert!(sw.continue_states_mut().is_none());

        let mut blk = ControlFrame::labeled_block("L".to_owned());
        assert!(!blk.accepts_unlabeled_break());
        assert_eq!(blk.label(), Some("L"));
        assert!(blk.continue_states_mut().is_none());

        let mut lp = ControlFrame::loop_(Some("LP".to_owned()));
        assert!(lp.accepts_unlabeled_break());
        assert_eq!(lp.label(), Some("LP"));
        assert!(lp.continue_states_mut().is_some());
    }

    #[test]
    fn sentinel_err_fast_path_refines_spill_reads_while_catching_intervening_clobbers() {
        let spills = [JsName::new("$r1".to_owned())];
        let cfg = VerifyConfig {
            spills: &spills,
            spills_exact: true,
            sentinel_err: Some("$se"),
            known_globals: BTreeSet::from(["$se", "$r1", "run_utf8", "other_call"]),
        };

        // 1. ASCII fast-path ternary into sentinel-err check: `f === $se` can only execute when
        //    `run_utf8(x)` ran (since `__rt.bstr_of` never returns the `$se` symbol), both from
        //    fresh entry (`Unavailable`) and after a prior call (`Clobbered`).
        let ok_decl = jsast::function(
            "from_utf8_caller",
            vec!["x".to_owned(), "is_ascii".to_owned()],
            vec![
                jsast::lets(vec![("f".to_owned(), None), ("err".to_owned(), None)]),
                jsast::expr_stmt(jsast::call(jsast::id("other_call"), vec![])),
                jsast::assign_stmt(
                    AssignTarget::ident("f"),
                    jsast::cond(
                        jsast::id("is_ascii"),
                        jsast::call(
                            jsast::member(jsast::id("__rt"), "bstr_of"),
                            vec![jsast::id("x")],
                        ),
                        jsast::call(jsast::id("run_utf8"), vec![jsast::id("x")]),
                    ),
                ),
                jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::id("f"), jsast::id("$se")),
                    vec![
                        jsast::assign_stmt(AssignTarget::ident("err"), jsast::id("$r1")),
                        jsast::assign_stmt(AssignTarget::ident("$r1"), Expr::Undefined),
                    ],
                ),
                jsast::ret(jsast::id("err")),
            ],
        );
        verify_decl(&ok_decl, &cfg)
            .expect("sentinel-guarded spill read after ASCII fast-path ternary must pass");

        // 2. An intervening clobbering call between the ternary and `if (f === $se)` MUST still
        //    fail verification!
        let bad_decl = jsast::function(
            "from_utf8_clobbered",
            vec!["x".to_owned(), "is_ascii".to_owned()],
            vec![
                jsast::lets(vec![("f".to_owned(), None), ("err".to_owned(), None)]),
                jsast::assign_stmt(
                    AssignTarget::ident("f"),
                    jsast::cond(
                        jsast::id("is_ascii"),
                        jsast::call(
                            jsast::member(jsast::id("__rt"), "bstr_of"),
                            vec![jsast::id("x")],
                        ),
                        jsast::call(jsast::id("run_utf8"), vec![jsast::id("x")]),
                    ),
                ),
                jsast::expr_stmt(jsast::call(jsast::id("other_call"), vec![])),
                jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::id("f"), jsast::id("$se")),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("err"),
                        jsast::id("$r1"),
                    )],
                ),
                jsast::ret(jsast::id("err")),
            ],
        );
        let errs = verify_decl(&bad_decl, &cfg)
            .expect_err("intervening call before sentinel check must still clobber $r1");
        assert!(errs.iter().any(|e| matches!(
            e,
            AstVerifyError::CrossCallScratchGlobal { name, .. } if name == "$r1"
        )));
    }

    #[test]
    fn fast_loop_check_catches_all_spills_and_labels() {
        let spills = [JsName::new("$r1".to_owned()), JsName::new("$r2".to_owned())];
        let cfg = VerifyConfig {
            spills: &spills,
            spills_exact: true,
            sentinel_err: Some("$se"),
            known_globals: BTreeSet::from(["$se", "$r1", "$r2", "producer", "sink", "other_call"]),
        };

        // 1. Deeply nested spill-free / i64-free loops (depth 12 would be 5^12 without fast path)
        //    still execute in O(AST) and catch bad labels, undeclared temps, and const reassigns.
        let mut inner = vec![
            jsast::const_("k", jsast::num(1.0)),
            jsast::assign_stmt(AssignTarget::ident("k"), jsast::num(2.0)),
            jsast::expr_stmt(jsast::id("$t42")),
            jsast::break_("NO_SUCH_LABEL"),
        ];
        for depth in (0..12).rev() {
            inner = vec![jsast::loop_forever(format!("L{depth}"), inner)];
        }
        let deep_spill_free = jsast::function("deep_spill_free", vec![], inner);
        let errs = verify_decl(&deep_spill_free, &cfg)
            .expect_err("fast-path deep loop must still catch all lexical and label errors");
        assert!(errs.contains(&AstVerifyError::ConstReassignment {
            name: "k".to_owned()
        }));
        assert!(errs.contains(&AstVerifyError::UndeclaredLocalTemp {
            name: "$t42".to_owned()
        }));
        assert!(errs.contains(&AstVerifyError::UnknownLabel {
            kind: "break",
            label: "NO_SUCH_LABEL".to_owned(),
        }));

        // 2. Loop starting with EMPTY pre_loop spills where the body writes `$r1` and then a
        //    clobbering call runs prior to loop exit / `return` MUST NOT treat empty `pre_loop`
        //    as converged, and MUST catch both the `ClobberedAfterSelfWrite` spill error and
        //    bad labels inside the loop.
        let loop_self_write_clobber = jsast::function(
            "loop_self_write_clobber",
            vec!["flag".to_owned()],
            vec![
                jsast::while_(
                    jsast::id("flag"),
                    vec![
                        jsast::assign_stmt(AssignTarget::ident("$r1"), jsast::num(7.0)),
                        jsast::if_(
                            jsast::id("flag"),
                            vec![jsast::expr_stmt(jsast::call(
                                jsast::id("other_call"),
                                vec![],
                            ))],
                        ),
                        jsast::if_(jsast::id("flag"), vec![jsast::continue_("MISSING_CONT")]),
                    ],
                ),
                jsast::ret(jsast::num(0.0)),
            ],
        );
        let errs = verify_decl(&loop_self_write_clobber, &cfg)
            .expect_err("loop-carried spill clobber before return + bad continue must fail");
        assert!(errs.iter().any(|e| matches!(
            e,
            AstVerifyError::CrossCallScratchGlobal { name, .. } if name == "$r1"
        )));
        assert!(errs.contains(&AstVerifyError::UnknownLabel {
            kind: "continue",
            label: "MISSING_CONT".to_owned(),
        }));

        // 3. Loop starting with EMPTY pre_loop i64 scratch where an i64 helper runs on iter 0
        //    and gets clobbered across the backedge before being read on iter 1 MUST fail.
        let loop_i64_clobber = jsast::function(
            "loop_i64_clobber",
            vec!["a".to_owned(), "b".to_owned(), "n".to_owned()],
            vec![
                jsast::let_("acc", jsast::num(0.0)),
                jsast::while_(
                    jsast::binary(BinOp::Gt, jsast::id("n"), jsast::num(0.0)),
                    vec![
                        jsast::if_(
                            jsast::binary(BinOp::StrictEq, jsast::id("n"), jsast::num(1.0)),
                            vec![jsast::assign_stmt(
                                AssignTarget::ident("acc"),
                                jsast::id(HELPER_HI),
                            )],
                        ),
                        jsast::expr_stmt(jsast::call(
                            jsast::id(HELPER_UDIV),
                            vec![
                                jsast::id("a"),
                                jsast::num(0.0),
                                jsast::id("b"),
                                jsast::num(0.0),
                            ],
                        )),
                        jsast::expr_stmt(jsast::call(jsast::id("other_call"), vec![])),
                    ],
                ),
                jsast::ret(jsast::id("acc")),
            ],
        );
        let i64_errs = verify_decl(&loop_i64_clobber, &cfg)
            .expect_err("loop-carried i64 scratch clobber must fail");
        assert!(i64_errs.iter().any(|e| matches!(
            e,
            AstVerifyError::CrossCallScratchGlobal { name, .. } if name == HELPER_HI
        )));

        // 4. Nested converged spill loop (producer + immediate read inside inner loop, no
        //    cross-iteration clobber) passes cleanly AND catches invalid break inside inner loop.
        let converged_nested_ok = jsast::function(
            "converged_nested_ok",
            vec!["n".to_owned()],
            vec![
                jsast::let_("out", jsast::num(0.0)),
                jsast::while_(
                    jsast::binary(BinOp::Gt, jsast::id("n"), jsast::num(0.0)),
                    vec![jsast::while_(
                        jsast::binary(BinOp::Gt, jsast::id("n"), jsast::num(1.0)),
                        vec![
                            jsast::expr_stmt(jsast::call(jsast::id("producer"), vec![])),
                            jsast::assign_stmt(AssignTarget::ident("out"), jsast::id("$r1")),
                            jsast::assign_stmt(AssignTarget::ident("$r1"), Expr::Undefined),
                            jsast::break_("NO_SUCH"),
                        ],
                    )],
                ),
                jsast::ret(jsast::id("out")),
            ],
        );
        let nested_errs = verify_decl(&converged_nested_ok, &cfg)
            .expect_err("converged nested spill loop must still catch unknown break label");
        assert_eq!(
            nested_errs,
            vec![AstVerifyError::UnknownLabel {
                kind: "break",
                label: "NO_SUCH".to_owned(),
            }]
        );
    }

    #[test]
    fn scratch_safe_leaf_rt_helpers_preserve_spills_while_callback_helpers_clobber() {
        let spills = [JsName::new("$r1".to_owned())];
        let cfg = VerifyConfig {
            spills: &spills,
            spills_exact: true,
            sentinel_err: None,
            known_globals: BTreeSet::from(["__rt"]),
        };

        // Regression test (`486_str_subslice_ptr_provenance` under ThinLTO + release-size):
        // flat-ABI `from_new_leaf` writes `$r1`, followed by a raw-slot init guard calling
        // `__rt._put` before reading `$r1` into the stored aggregate.
        let put_guard_decl = jsast::function(
            "btree_insert_raw_put_guard",
            vec!["slot".to_owned(), "leaf".to_owned()],
            vec![
                jsast::let_(
                    "height",
                    jsast::call(jsast::id("from_new_leaf"), vec![jsast::id("leaf")]),
                ),
                jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::index(
                            jsast::member(jsast::id("slot"), "$b"),
                            jsast::member(jsast::id("slot"), "$o"),
                        ),
                        Expr::Undefined,
                    ),
                    vec![jsast::expr_stmt(jsast::call(
                        jsast::member(jsast::id("__rt"), "_put"),
                        vec![
                            jsast::member(jsast::id("slot"), "$b"),
                            jsast::member(jsast::id("slot"), "$o"),
                            jsast::object(vec![]),
                        ],
                    ))],
                ),
                jsast::assign_stmt(
                    AssignTarget::member(
                        jsast::index(
                            jsast::member(jsast::id("slot"), "$b"),
                            jsast::member(jsast::id("slot"), "$o"),
                        ),
                        "root",
                    ),
                    jsast::object(vec![
                        ("height".to_owned(), jsast::id("height")),
                        ("node".to_owned(), jsast::id("$r1")),
                    ]),
                ),
            ],
        );
        verify_decl(&put_guard_decl, &cfg)
            .unwrap_or_else(|e| panic!("__rt._put guard must not clobber $r1: {e:?}"));

        // Other verified zero-callback leaf helpers emitted around stores and projections must
        // likewise preserve live flat-ABI spill registers.
        for helper_name in ["_put", "_put_tracked", "overwrite", "prefix", "unproject"] {
            let decl = jsast::function(
                "leaf_helper_preserves_r1",
                vec!["a".to_owned(), "b".to_owned(), "c".to_owned()],
                vec![
                    jsast::let_(
                        "head",
                        jsast::call(jsast::id("flat_producer"), vec![jsast::id("a")]),
                    ),
                    jsast::expr_stmt(jsast::call(
                        jsast::member(jsast::id("__rt"), helper_name),
                        vec![jsast::id("a"), jsast::id("b"), jsast::id("c")],
                    )),
                    jsast::ret(jsast::object(vec![
                        ("head".to_owned(), jsast::id("head")),
                        ("tail".to_owned(), jsast::id("$r1")),
                    ])),
                ],
            );
            verify_decl(&decl, &cfg).unwrap_or_else(|e| {
                panic!("zero-callback leaf helper `__rt.{helper_name}` must not clobber $r1: {e:?}")
            });
        }

        // Fail closed: callback-invoking runtime helpers MUST still clobber `$r1`.
        for clobber_helper in ["bt_get", "slice_sort_val", "js_catch_unwind", "box_mut"] {
            let bad_decl = jsast::function(
                "callback_helper_clobbers_r1",
                vec!["a".to_owned(), "b".to_owned(), "cb".to_owned()],
                vec![
                    jsast::let_(
                        "head",
                        jsast::call(jsast::id("flat_producer"), vec![jsast::id("a")]),
                    ),
                    jsast::expr_stmt(jsast::call(
                        jsast::member(jsast::id("__rt"), clobber_helper),
                        vec![jsast::id("a"), jsast::id("b"), jsast::id("cb")],
                    )),
                    jsast::ret(jsast::object(vec![
                        ("head".to_owned(), jsast::id("head")),
                        ("tail".to_owned(), jsast::id("$r1")),
                    ])),
                ],
            );
            let Err(errs) = verify_decl(&bad_decl, &cfg) else {
                panic!("callback helper `__rt.{clobber_helper}` must clobber $r1");
            };
            assert!(
                errs.iter().any(|e| matches!(
                    e,
                    AstVerifyError::CrossCallScratchGlobal { name, .. } if name == "$r1"
                )),
                "expected CrossCallScratchGlobal for $r1 on `__rt.{clobber_helper}`, got: {errs:?}"
            );
        }
    }

    fn verify_hoisted(
        stmt: &Stmt,
        immutable_slices: Option<&HashSet<String>>,
        readonly_callees: Option<&BTreeSet<JsName>>,
    ) -> Result<(), Vec<AstVerifyError>> {
        let cfg = VerifyConfig::default();
        let hoisted = HoistedVerifyConfig {
            immutable_slices,
            readonly_callees,
            prop_freshness: HoistedPropFreshness::Full,
        };
        verify_decl_with_hoisted(stmt, &cfg, &hoisted)
    }

    #[test]
    fn coalesce_verifier_accepts_disjoint_and_rejects_straight_line_overlap() {
        let rename = HashMap::from([("b".to_owned(), "a".to_owned())]);

        // Disjoint sequential lifetimes: `a` dies before `b` is written.
        let disjoint = vec![
            jsast::assign_stmt(AssignTarget::ident("a"), jsast::num(1.0)),
            jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("a")])),
            jsast::assign_stmt(AssignTarget::ident("b"), jsast::num(2.0)),
            jsast::ret(jsast::id("b")),
        ];
        verify_coalesce_renames(&disjoint, &[], &rename)
            .expect("disjoint sequential lifetimes must verify");

        // Conditional init before later disjoint lifetime: `Uninit ⊔ Holds(b) = Holds(b)`.
        let cond_before = vec![
            jsast::if_(
                jsast::id("g"),
                vec![jsast::assign_stmt(
                    AssignTarget::ident("b"),
                    jsast::num(2.0),
                )],
            ),
            jsast::if_(
                jsast::id("g"),
                vec![jsast::expr_stmt(jsast::call(
                    jsast::id("sink"),
                    vec![jsast::id("b")],
                ))],
            ),
            jsast::assign_stmt(AssignTarget::ident("a"), jsast::num(1.0)),
            jsast::ret(jsast::id("a")),
        ];
        verify_coalesce_renames(&cond_before, &["g".to_owned()], &rename)
            .expect("guarded init prior to disjoint reuse must verify");

        // Overlapping straight-line lifetimes: `b` clobbers live `a`.
        let overlap = vec![
            jsast::assign_stmt(AssignTarget::ident("a"), jsast::num(1.0)),
            jsast::assign_stmt(AssignTarget::ident("b"), jsast::num(2.0)),
            jsast::ret(jsast::binary(BinOp::Add, jsast::id("a"), jsast::id("b"))),
        ];
        let errs = verify_coalesce_renames(&overlap, &[], &rename)
            .expect_err("overlapping straight-line rename must fail");
        assert!(errs.contains(&AstVerifyError::CoalesceInterference {
            orig: "a".to_owned(),
            slot: "a".to_owned(),
            clobbered_by: Some("b".to_owned()),
        }));

        // Param mapped to same slot as overwritten local is caught.
        let param_clobber = vec![
            jsast::assign_stmt(AssignTarget::ident("b"), jsast::num(9.0)),
            jsast::ret(jsast::id("a")),
        ];
        let param_errs = verify_coalesce_renames(&param_clobber, &["a".to_owned()], &rename)
            .expect_err("clobbering live parameter slot must fail");
        assert!(param_errs.contains(&AstVerifyError::CoalesceInterference {
            orig: "a".to_owned(),
            slot: "a".to_owned(),
            clobbered_by: Some("b".to_owned()),
        }));
    }

    #[test]
    fn coalesce_verifier_catches_try_catch_switch_loop_shortcircuit_and_eval_order() {
        let rename = HashMap::from([("b".to_owned(), "a".to_owned())]);

        // 1. `try`/`catch` unwind edge: `b = 2` inside `try` clobbers `a` read in `catch`.
        let try_bad = vec![
            jsast::assign_stmt(AssignTarget::ident("a"), jsast::num(1.0)),
            Stmt::TryCatch {
                body: vec![
                    jsast::assign_stmt(AssignTarget::ident("b"), jsast::num(2.0)),
                    jsast::expr_stmt(jsast::call(jsast::id("may_throw"), vec![])),
                ],
                binding: "e".to_owned(),
                handler: vec![jsast::ret(jsast::id("a"))],
            },
            jsast::ret(jsast::num(0.0)),
        ];
        let try_errs = verify_coalesce_renames(&try_bad, &[], &rename)
            .expect_err("try/catch unwind clobber must fail");
        assert!(try_errs.iter().any(|e| matches!(
            e,
            AstVerifyError::CoalesceInterference { orig, slot, .. } if orig == "a" && slot == "a"
        )));

        // 2. `switch` fallthrough: `case 0` writes `b` and falls through into `case 1` reading `a`.
        let switch_bad = vec![
            jsast::assign_stmt(AssignTarget::ident("a"), jsast::num(1.0)),
            Stmt::Switch(
                jsast::id("tag"),
                vec![
                    SwitchCase::single(
                        jsast::num(0.0),
                        vec![jsast::assign_stmt(
                            AssignTarget::ident("b"),
                            jsast::num(2.0),
                        )],
                    ),
                    SwitchCase::single(jsast::num(1.0), vec![jsast::ret(jsast::id("a"))]),
                ],
            ),
            jsast::ret(jsast::num(0.0)),
        ];
        let sw_errs = verify_coalesce_renames(&switch_bad, &["tag".to_owned()], &rename)
            .expect_err("switch fallthrough clobber must fail");
        assert!(sw_errs.iter().any(|e| matches!(
            e,
            AstVerifyError::CoalesceInterference { orig, slot, .. } if orig == "a" && slot == "a"
        )));

        // 3. `while` / `LoopForever` / labeled `continue` backedge clobber.
        let loop_bad = vec![
            jsast::assign_stmt(AssignTarget::ident("a"), jsast::num(1.0)),
            jsast::labeled(
                "L",
                jsast::while_(
                    jsast::id("cond"),
                    vec![
                        jsast::if_(
                            jsast::id("flag"),
                            vec![
                                jsast::assign_stmt(AssignTarget::ident("b"), jsast::num(2.0)),
                                jsast::continue_("L"),
                            ],
                        ),
                        jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("a")])),
                    ],
                ),
            ),
        ];
        let lp_errs =
            verify_coalesce_renames(&loop_bad, &["cond".to_owned(), "flag".to_owned()], &rename)
                .expect_err("labeled continue backedge clobber must fail");
        assert!(lp_errs.iter().any(|e| matches!(
            e,
            AstVerifyError::CoalesceInterference { orig, slot, .. } if orig == "a" && slot == "a"
        )));

        let forever_bad = vec![
            jsast::assign_stmt(AssignTarget::ident("a"), jsast::num(1.0)),
            Stmt::LoopForever(vec![
                jsast::if_(jsast::id("done"), vec![jsast::ret(jsast::id("a"))]),
                jsast::assign_stmt(AssignTarget::ident("b"), jsast::num(2.0)),
            ]),
        ];
        let forever_errs = verify_coalesce_renames(&forever_bad, &["done".to_owned()], &rename)
            .expect_err("LoopForever backedge clobber must fail");
        assert!(forever_errs.iter().any(|e| matches!(
            e,
            AstVerifyError::CoalesceInterference { orig, slot, .. } if orig == "a" && slot == "a"
        )));

        // 4. Short-circuit `&&` / `||`: conditional RHS clobbers live `a`.
        let sc_bad = vec![
            jsast::assign_stmt(AssignTarget::ident("a"), jsast::num(1.0)),
            jsast::expr_stmt(jsast::binary(
                BinOp::And,
                jsast::id("flag"),
                jsast::assign(AssignTarget::ident("b"), jsast::num(2.0)),
            )),
            jsast::ret(jsast::id("a")),
        ];
        let sc_errs = verify_coalesce_renames(&sc_bad, &["flag".to_owned()], &rename)
            .expect_err("short-circuit && clobber must fail");
        assert!(sc_errs.iter().any(|e| matches!(
            e,
            AstVerifyError::CoalesceInterference { orig, slot, .. } if orig == "a" && slot == "a"
        )));

        // 5. `arr[i] = rhs` LHS-before-RHS evaluation order.
        let idx_rename = HashMap::from([("b".to_owned(), "i".to_owned())]);
        // Valid: LHS evaluates `i` first, then RHS writes `b` (dead `i`).
        let lhs_first_ok = vec![
            jsast::assign_stmt(AssignTarget::ident("i"), jsast::num(0.0)),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("arr"), jsast::id("i")),
                jsast::assign(AssignTarget::ident("b"), jsast::num(42.0)),
            ),
            jsast::ret(jsast::id("b")),
        ];
        verify_coalesce_renames(&lhs_first_ok, &["arr".to_owned()], &idx_rename)
            .expect("LHS reading `i` before RHS writes `b` is valid in JS");

        // Invalid: LHS index writes `i = 0` BEFORE RHS reads `b`!
        let lhs_clobbers_rhs_bad = vec![
            jsast::assign_stmt(AssignTarget::ident("b"), jsast::num(42.0)),
            jsast::assign_stmt(
                AssignTarget::index(
                    jsast::id("arr"),
                    jsast::assign(AssignTarget::ident("i"), jsast::num(0.0)),
                ),
                jsast::id("b"),
            ),
        ];
        let order_errs =
            verify_coalesce_renames(&lhs_clobbers_rhs_bad, &["arr".to_owned()], &idx_rename)
                .expect_err("LHS index write to `i` before RHS read of `b` must fail");
        assert!(order_errs.contains(&AstVerifyError::CoalesceInterference {
            orig: "b".to_owned(),
            slot: "i".to_owned(),
            clobbered_by: Some("i".to_owned()),
        }));
    }

    #[test]
    fn compiler_local_temp_covers_hoisted_prefixes_while_excluding_module_hc0() {
        for temp in [
            "$hp_0", "$hb_0", "$ho_0", "$hl_0", "$hw_0", "$ha_0", "$hc_0", "$hv_0", "$hi_0",
            "$hm_0", "$fn_0", "$lp_0", "$iv_0", "$sb_0", "$so_0", "$gm_0", "$df_0", "$dp_0",
            "$dr_0", "$dd_0", "$dv_0",
        ] {
            assert!(
                is_compiler_local_temp(temp),
                "expected `{temp}` to be recognized as compiler local temp"
            );
        }
        assert!(
            !is_compiler_local_temp("$hc0"),
            "module-level `$hc0` (no underscore) must stay excluded"
        );
        assert!(
            !is_compiler_local_temp("$hc_h0123456789abcdef"),
            "partition-hashed `$hc_h*` must stay excluded"
        );

        // Module-level `$hc_0` in `known_globals` passes `verify_decl`.
        let cfg_with_global = VerifyConfig {
            known_globals: BTreeSet::from(["$hc_0"]),
            ..VerifyConfig::default()
        };
        let mod_const_decl = jsast::function(
            "reads_hc_global",
            vec![],
            vec![jsast::ret(jsast::id("$hc_0"))],
        );
        verify_decl(&mod_const_decl, &cfg_with_global)
            .expect("$hc_0 listed in known_globals must verify");
    }

    #[test]
    fn hoisted_init_accepts_valid_guarded_hoists_and_rejects_unguarded_or_mismatched_reads() {
        // 1. Valid guarded hoist `if (i < n) { $hb_0 = a.buf; } while (i < n) { ... $hb_0[i] ... }`.
        let guarded_ok = jsast::function(
            "guarded_while_ok",
            vec!["a".to_owned(), "n".to_owned()],
            vec![
                jsast::lets(vec![
                    ("i".to_owned(), Some(jsast::num(0.0))),
                    ("acc".to_owned(), Some(jsast::num(0.0))),
                    ("$hb_0".to_owned(), None),
                ]),
                // Folded iter-0 guard `0 < n` matches `while (i < n)` via `i = 0`!
                jsast::if_(
                    jsast::binary(BinOp::Lt, jsast::num(0.0), jsast::id("n")),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("$hb_0"),
                        jsast::member(jsast::id("a"), "buf"),
                    )],
                ),
                jsast::while_(
                    jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                    vec![
                        Stmt::ExprStmt(jsast::compound_assign(
                            CompoundOp::Add,
                            AssignTarget::ident("acc"),
                            jsast::index(jsast::id("$hb_0"), jsast::id("i")),
                        )),
                        jsast::assign_stmt(
                            AssignTarget::ident("i"),
                            jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                        ),
                    ],
                ),
                jsast::ret(jsast::id("acc")),
            ],
        );
        verify_hoisted(&guarded_ok, None, None)
            .expect("folded iter-0 guarded hoist into matching while loop must verify");

        // 2. Valid `for (;;)` with `if (i >= n) break;` exit guard + negated pre-loop guard.
        let forever_guarded_ok = jsast::function(
            "guarded_forever_ok",
            vec!["a".to_owned(), "i".to_owned(), "n".to_owned()],
            vec![
                jsast::let_uninit("$hb_0"),
                jsast::if_(
                    jsast::not(jsast::binary(BinOp::Ge, jsast::id("i"), jsast::id("n"))),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("$hb_0"),
                        jsast::member(jsast::id("a"), "buf"),
                    )],
                ),
                Stmt::LoopForever(vec![
                    jsast::if_(
                        jsast::binary(BinOp::Ge, jsast::id("i"), jsast::id("n")),
                        vec![Stmt::Break(None)],
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("i"),
                        jsast::binary(
                            BinOp::Add,
                            jsast::index(jsast::id("$hb_0"), jsast::id("i")),
                            jsast::num(1.0),
                        ),
                    ),
                ]),
                jsast::ret(jsast::id("i")),
            ],
        );
        verify_hoisted(&forever_guarded_ok, None, None)
            .expect("negated exit-guard hoist into LoopForever must verify");

        // 3. Valid SoA short-circuit guard initializing `$hb_0` and `$hc_0` inside `if` condition.
        let soa_ok = jsast::function(
            "soa_short_circuit_ok",
            vec!["d".to_owned()],
            vec![
                jsast::lets(vec![
                    ("$hb_0".to_owned(), None),
                    ("$hc_0".to_owned(), None),
                    ("$hv_0".to_owned(), None),
                ]),
                jsast::if_(
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(
                            BinOp::StrictNe,
                            jsast::assign(
                                AssignTarget::ident("$hb_0"),
                                jsast::member(jsast::id("d"), "$b"),
                            ),
                            jsast::null(),
                        ),
                        jsast::binary(
                            BinOp::Or,
                            jsast::method_call(
                                jsast::id("ArrayBuffer"),
                                "isView",
                                vec![jsast::assign(
                                    AssignTarget::ident("$hc_0"),
                                    jsast::member(jsast::id("$hb_0"), "f0"),
                                )],
                            ),
                            jsast::method_call(
                                jsast::id("Array"),
                                "isArray",
                                vec![jsast::id("$hc_0")],
                            ),
                        ),
                    ),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("$hv_0"),
                            jsast::index(jsast::id("$hc_0"), jsast::num(0.0)),
                        ),
                        jsast::ret(jsast::id("$hv_0")),
                    ],
                ),
                jsast::ret(jsast::num(0.0)),
            ],
        );
        verify_hoisted(&soa_ok, None, None).expect("SoA short-circuit condition init must verify");

        // 4. Unguarded read after conditional init MUST fail with `HoistedUseBeforeInit`.
        let unguarded_bad = jsast::function(
            "unguarded_read_bad",
            vec!["a".to_owned(), "flag".to_owned()],
            vec![
                jsast::let_uninit("$hp_0"),
                jsast::if_(
                    jsast::id("flag"),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("$hp_0"),
                        jsast::member(jsast::id("a"), "f"),
                    )],
                ),
                jsast::ret(jsast::id("$hp_0")),
            ],
        );
        let errs = verify_hoisted(&unguarded_bad, None, None)
            .expect_err("reading conditionally initialized $hp_0 without guard must fail");
        assert!(errs.contains(&AstVerifyError::HoistedUseBeforeInit {
            name: "$hp_0".to_owned(),
        }));

        // 5. Mismatched guard (`g1` vs `g2`) MUST fail with `HoistedUseBeforeInit`.
        let mismatched_bad = jsast::function(
            "mismatched_guard_bad",
            vec!["a".to_owned(), "g1".to_owned(), "g2".to_owned()],
            vec![
                jsast::let_uninit("$hb_0"),
                jsast::if_(
                    jsast::id("g1"),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("$hb_0"),
                        jsast::member(jsast::id("a"), "buf"),
                    )],
                ),
                jsast::while_(
                    jsast::id("g2"),
                    vec![jsast::ret(jsast::index(
                        jsast::id("$hb_0"),
                        jsast::num(0.0),
                    ))],
                ),
                jsast::ret(jsast::num(0.0)),
            ],
        );
        let mis_errs = verify_hoisted(&mismatched_bad, None, None)
            .expect_err("mismatched while guard must fail");
        assert!(mis_errs.contains(&AstVerifyError::HoistedUseBeforeInit {
            name: "$hb_0".to_owned(),
        }));
    }

    #[test]
    fn hoisted_prop_freshness_catches_direct_write_mutating_call_and_try_throw() {
        // 1. Direct property overwrite stales `$hp_0`.
        let direct_write = jsast::function(
            "stale_direct_write",
            vec!["a".to_owned()],
            vec![
                jsast::let_("$hp_0", jsast::member(jsast::id("a"), "f")),
                jsast::assign_stmt(AssignTarget::member(jsast::id("a"), "f"), jsast::num(99.0)),
                jsast::ret(jsast::id("$hp_0")),
            ],
        );
        let dw_errs =
            verify_hoisted(&direct_write, None, None).expect_err("direct write must stale $hp_0");
        assert!(dw_errs.iter().any(
            |e| matches!(e, AstVerifyError::StaleHoistedProp { name, .. } if name == "$hp_0")
        ));

        // 2. Non-readonly mutating call stales `$hp_0` on escaped param, while `readonly_callees`
        //    and `immutable_slices` preserve freshness.
        let mut_call = jsast::function(
            "stale_mut_call",
            vec!["a".to_owned()],
            vec![
                jsast::let_("$hp_0", jsast::member(jsast::id("a"), "f")),
                jsast::expr_stmt(jsast::call(jsast::id("mutate_heap"), vec![])),
                jsast::ret(jsast::id("$hp_0")),
            ],
        );
        let mc_errs =
            verify_hoisted(&mut_call, None, None).expect_err("mutating call must stale $hp_0");
        assert!(mc_errs.iter().any(
            |e| matches!(e, AstVerifyError::StaleHoistedProp { name, .. } if name == "$hp_0")
        ));

        let ro_set = BTreeSet::from([JsName::new("mutate_heap".to_owned())]);
        verify_hoisted(&mut_call, None, Some(&ro_set))
            .expect("proven readonly callee must preserve $hp_0");

        let imm_slices = HashSet::from(["s".to_owned()]);
        let slice_across_call = jsast::function(
            "imm_slice_across_call",
            vec!["s".to_owned()],
            vec![
                jsast::let_("$hb_0", jsast::member(jsast::id("s"), "$b")),
                jsast::expr_stmt(jsast::call(jsast::id("mutate_heap"), vec![])),
                jsast::ret(jsast::index(jsast::id("$hb_0"), jsast::num(0.0))),
            ],
        );
        verify_hoisted(&slice_across_call, Some(&imm_slices), None)
            .expect("immutable slice descriptor $hb_0 must survive mutating call");

        // 3. `try`/`catch` throw after write or catchable panic stales `$hp_0` in `catch`.
        let try_throw_bad = jsast::function(
            "stale_try_throw",
            vec!["a".to_owned()],
            vec![
                jsast::let_("$hp_0", jsast::member(jsast::id("a"), "f")),
                Stmt::TryCatch {
                    body: vec![
                        jsast::assign_stmt(
                            AssignTarget::member(jsast::id("a"), "f"),
                            jsast::num(7.0),
                        ),
                        Stmt::Throw(jsast::num(1.0)),
                    ],
                    binding: "e".to_owned(),
                    handler: vec![jsast::ret(jsast::id("$hp_0"))],
                },
                jsast::ret(jsast::num(0.0)),
            ],
        );
        let tt_errs = verify_hoisted(&try_throw_bad, None, None)
            .expect_err("throw after property write inside try must stale $hp_0 in catch");
        assert!(tt_errs.iter().any(
            |e| matches!(e, AstVerifyError::StaleHoistedProp { name, .. } if name == "$hp_0")
        ));

        // 4. Non-escaping fresh local object survives unrelated mutating call.
        let fresh_ok = jsast::function(
            "fresh_local_ok",
            vec![],
            vec![
                jsast::let_("v", jsast::object(vec![("f".to_owned(), jsast::num(10.0))])),
                jsast::let_("$hp_0", jsast::member(jsast::id("v"), "f")),
                jsast::expr_stmt(jsast::call(jsast::id("unrelated_call"), vec![])),
                jsast::ret(jsast::id("$hp_0")),
            ],
        );
        verify_hoisted(&fresh_ok, None, None)
            .expect("non-escaping fresh local object must survive unrelated call");
    }

    #[test]
    fn promoted_counter_writeback_passes_when_flushed_and_catches_missing_flushes() {
        // 1. Valid `$lp_0` promotion with writebacks on early return, call, and loop exit.
        let valid_counter = jsast::function(
            "counter_ok",
            vec!["a".to_owned(), "n".to_owned()],
            vec![
                jsast::let_("$lp_0", jsast::member(jsast::id("a"), "pos")),
                jsast::while_(
                    jsast::binary(BinOp::Lt, jsast::id("$lp_0"), jsast::id("n")),
                    vec![
                        Stmt::ExprStmt(jsast::compound_assign(
                            CompoundOp::Add,
                            AssignTarget::ident("$lp_0"),
                            jsast::num(1.0),
                        )),
                        jsast::if_(
                            jsast::binary(BinOp::StrictEq, jsast::id("$lp_0"), jsast::num(5.0)),
                            vec![
                                jsast::assign_stmt(
                                    AssignTarget::member(jsast::id("a"), "pos"),
                                    jsast::id("$lp_0"),
                                ),
                                jsast::ret(jsast::num(1.0)),
                            ],
                        ),
                        jsast::if_(
                            jsast::binary(BinOp::StrictEq, jsast::id("$lp_0"), jsast::num(3.0)),
                            vec![
                                jsast::assign_stmt(
                                    AssignTarget::member(jsast::id("a"), "pos"),
                                    jsast::id("$lp_0"),
                                ),
                                jsast::expr_stmt(jsast::call(jsast::id("helper"), vec![])),
                                jsast::assign_stmt(
                                    AssignTarget::ident("$lp_0"),
                                    jsast::member(jsast::id("a"), "pos"),
                                ),
                            ],
                        ),
                    ],
                ),
                jsast::assign_stmt(
                    AssignTarget::member(jsast::id("a"), "pos"),
                    jsast::id("$lp_0"),
                ),
                jsast::ret(jsast::num(0.0)),
            ],
        );
        verify_hoisted(&valid_counter, None, None)
            .expect("properly flushed $lp_0 counter must verify");

        // 2. Missing writeback on early `return`.
        let missing_ret = jsast::function(
            "counter_missing_ret",
            vec!["a".to_owned(), "n".to_owned()],
            vec![
                jsast::let_("$lp_0", jsast::member(jsast::id("a"), "pos")),
                jsast::while_(
                    jsast::binary(BinOp::Lt, jsast::id("$lp_0"), jsast::id("n")),
                    vec![
                        Stmt::ExprStmt(jsast::compound_assign(
                            CompoundOp::Add,
                            AssignTarget::ident("$lp_0"),
                            jsast::num(1.0),
                        )),
                        jsast::if_(
                            jsast::binary(BinOp::StrictEq, jsast::id("$lp_0"), jsast::num(5.0)),
                            vec![jsast::ret(jsast::num(1.0))],
                        ),
                    ],
                ),
                jsast::assign_stmt(
                    AssignTarget::member(jsast::id("a"), "pos"),
                    jsast::id("$lp_0"),
                ),
                jsast::ret(jsast::num(0.0)),
            ],
        );
        let ret_errs = verify_hoisted(&missing_ret, None, None)
            .expect_err("missing $lp_0 writeback on early return must fail");
        assert!(ret_errs.iter().any(|e| matches!(
            e,
            AstVerifyError::MissingCounterWriteback { name, .. } if name == "$lp_0"
        )));

        // 3. Missing writeback on outer labeled `break`.
        let missing_outer_break = jsast::function(
            "counter_missing_outer_break",
            vec!["a".to_owned(), "n".to_owned(), "abort".to_owned()],
            vec![
                jsast::let_uninit("$lp_0"),
                jsast::loop_forever(
                    "OUTER",
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("$lp_0"),
                            jsast::member(jsast::id("a"), "pos"),
                        ),
                        jsast::while_(
                            jsast::binary(BinOp::Lt, jsast::id("$lp_0"), jsast::id("n")),
                            vec![
                                Stmt::ExprStmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    AssignTarget::ident("$lp_0"),
                                    jsast::num(1.0),
                                )),
                                jsast::if_(jsast::id("abort"), vec![jsast::break_("OUTER")]),
                            ],
                        ),
                        jsast::assign_stmt(
                            AssignTarget::member(jsast::id("a"), "pos"),
                            jsast::id("$lp_0"),
                        ),
                        jsast::break_("OUTER"),
                    ],
                ),
                jsast::ret(jsast::num(0.0)),
            ],
        );
        let brk_errs = verify_hoisted(&missing_outer_break, None, None)
            .expect_err("missing $lp_0 writeback on outer break must fail");
        assert!(brk_errs.iter().any(|e| matches!(
            e,
            AstVerifyError::MissingCounterWriteback { name, .. } if name == "$lp_0"
        )));

        // 4. Missing writeback before mutating call.
        let missing_call = jsast::function(
            "counter_missing_call",
            vec!["a".to_owned(), "n".to_owned()],
            vec![
                jsast::let_("$lp_0", jsast::member(jsast::id("a"), "pos")),
                jsast::while_(
                    jsast::binary(BinOp::Lt, jsast::id("$lp_0"), jsast::id("n")),
                    vec![
                        Stmt::ExprStmt(jsast::compound_assign(
                            CompoundOp::Add,
                            AssignTarget::ident("$lp_0"),
                            jsast::num(1.0),
                        )),
                        jsast::expr_stmt(jsast::call(jsast::id("observe_state"), vec![])),
                    ],
                ),
                jsast::assign_stmt(
                    AssignTarget::member(jsast::id("a"), "pos"),
                    jsast::id("$lp_0"),
                ),
                jsast::ret(jsast::num(0.0)),
            ],
        );
        let call_errs = verify_hoisted(&missing_call, None, None)
            .expect_err("missing $lp_0 writeback before mutating call must fail");
        assert!(call_errs.iter().any(|e| matches!(
            e,
            AstVerifyError::MissingCounterWriteback { name, .. } if name == "$lp_0"
        )));
    }

    #[test]
    fn hoisted_init_accepts_deep_iterator_chain_promoted_loop_guard() {
        // Deep iterator chain (`$lp_0 = $v4.pos`, `$v4 = $v3.it`, ..., `$v1 = self.iter`):
        // `if ($v4.pos !== $hp_0)` paired with `if ($lp_0 === $hp_0) break;` must discharge
        // regardless of how many local-alias hops precede `$v4`.
        let deep_chain_promoted_ok = jsast::function(
            "deep_chain_promoted_guarded_ok",
            vec!["self".to_owned()],
            vec![
                jsast::lets(vec![
                    ("$v1".to_owned(), None),
                    ("$v2".to_owned(), None),
                    ("$v3".to_owned(), None),
                    ("$v4".to_owned(), None),
                    ("$hp_0".to_owned(), None),
                    ("$hp_1".to_owned(), None),
                    ("$hb_0".to_owned(), None),
                    ("$ho_0".to_owned(), None),
                    ("$lp_0".to_owned(), None),
                    ("acc".to_owned(), Some(jsast::num(0.0))),
                ]),
                jsast::assign_stmt(
                    AssignTarget::ident("$v1"),
                    jsast::member(jsast::id("self"), "iter"),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("$v2"),
                    jsast::member(jsast::id("$v1"), "iter"),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("$v3"),
                    jsast::member(jsast::id("$v2"), "iter"),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("$v4"),
                    jsast::member(jsast::id("$v3"), "it"),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("$hp_0"),
                    jsast::member(jsast::id("$v4"), "end"),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("$hp_1"),
                    jsast::member(jsast::id("$v4"), "ptr"),
                ),
                jsast::if_(
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::member(jsast::id("$v4"), "pos"),
                        jsast::id("$hp_0"),
                    ),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("$hb_0"),
                            jsast::member(jsast::id("$hp_1"), "$b"),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("$ho_0"),
                            jsast::member(jsast::id("$hp_1"), "$o"),
                        ),
                    ],
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("$lp_0"),
                    jsast::member(jsast::id("$v4"), "pos"),
                ),
                Stmt::LoopForever(vec![
                    jsast::if_(
                        jsast::binary(BinOp::StrictEq, jsast::id("$lp_0"), jsast::id("$hp_0")),
                        vec![Stmt::Break(None)],
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("acc"),
                        jsast::binary(
                            BinOp::Add,
                            jsast::id("acc"),
                            jsast::index(
                                jsast::id("$hb_0"),
                                jsast::binary(BinOp::Add, jsast::id("$ho_0"), jsast::id("$lp_0")),
                            ),
                        ),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("$lp_0"),
                        jsast::binary(BinOp::Add, jsast::id("$lp_0"), jsast::num(1.0)),
                    ),
                ]),
                jsast::assign_stmt(
                    AssignTarget::member(jsast::id("$v4"), "pos"),
                    jsast::id("$lp_0"),
                ),
                jsast::ret(jsast::id("acc")),
            ],
        );
        verify_hoisted(&deep_chain_promoted_ok, None, None)
            .expect("deep iterator chain `$lp_0 = $v4.pos` guarded hoist must verify");
    }

    #[test]
    fn hoisted_init_accepts_cached_bool_loop_guards_and_rejects_mismatched_or_clobbered() {
        // 1. Valid `for (;;)` with live post-loop boolean condition `c = l < i; if (c) { ... } else { break; }`
        //    (matches `marked` `tok_list` / `tok_code` / `block_tokens` guarded `$hb`/`$ho`/`$hl` hoists).
        let cached_cmp_ok = jsast::function(
            "cached_cmp_guarded_ok",
            vec!["m".to_owned(), "i".to_owned()],
            vec![
                jsast::lets(vec![
                    ("l".to_owned(), Some(jsast::num(0.0))),
                    ("c".to_owned(), None),
                    ("$hb_1".to_owned(), None),
                    ("$ho_1".to_owned(), None),
                ]),
                jsast::if_(
                    jsast::binary(BinOp::Lt, jsast::id("l"), jsast::id("i")),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("$hb_1"),
                            jsast::member(jsast::id("m"), "$b"),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("$ho_1"),
                            jsast::member(jsast::id("m"), "$o"),
                        ),
                    ],
                ),
                Stmt::LoopForever(vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("c"),
                        jsast::binary(BinOp::Lt, jsast::id("l"), jsast::id("i")),
                    ),
                    jsast::if_else(
                        jsast::id("c"),
                        vec![jsast::if_else(
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::index(
                                    jsast::id("$hb_1"),
                                    jsast::binary(BinOp::Add, jsast::id("$ho_1"), jsast::id("l")),
                                ),
                                jsast::num(32.0),
                            ),
                            vec![jsast::assign_stmt(
                                AssignTarget::ident("l"),
                                jsast::binary(BinOp::Add, jsast::id("l"), jsast::num(1.0)),
                            )],
                            vec![Stmt::Break(None)],
                        )],
                        vec![Stmt::Break(None)],
                    ),
                ]),
                jsast::ret(jsast::cond(jsast::id("c"), jsast::id("l"), jsast::num(0.0))),
            ],
        );
        verify_hoisted(&cached_cmp_ok, None, None).expect(
            "guarded hoist into `for (;;) { c = l < i; if (c) ... else break; }` must verify",
        );

        // 2. Folded iter-0 guard (`0 < i` via `l = 0`) paired with `c = l < i; if (c)` inside loop
        //    must also verify across backedge fixpoint iterations.
        let folded_cached_cmp_ok = jsast::function(
            "folded_cached_cmp_guarded_ok",
            vec!["m".to_owned(), "i".to_owned()],
            vec![
                jsast::lets(vec![
                    ("l".to_owned(), Some(jsast::num(0.0))),
                    ("c".to_owned(), None),
                    ("$hb_1".to_owned(), None),
                    ("$ho_1".to_owned(), None),
                ]),
                jsast::if_(
                    jsast::binary(BinOp::Lt, jsast::num(0.0), jsast::id("i")),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("$hb_1"),
                            jsast::member(jsast::id("m"), "$b"),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("$ho_1"),
                            jsast::member(jsast::id("m"), "$o"),
                        ),
                    ],
                ),
                Stmt::LoopForever(vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("c"),
                        jsast::binary(BinOp::Lt, jsast::id("l"), jsast::id("i")),
                    ),
                    jsast::if_else(
                        jsast::id("c"),
                        vec![jsast::assign_stmt(
                            AssignTarget::ident("l"),
                            jsast::binary(
                                BinOp::Add,
                                jsast::index(
                                    jsast::id("$hb_1"),
                                    jsast::binary(BinOp::Add, jsast::id("$ho_1"), jsast::id("l")),
                                ),
                                jsast::num(1.0),
                            ),
                        )],
                        vec![Stmt::Break(None)],
                    ),
                ]),
                jsast::ret(jsast::id("l")),
            ],
        );
        verify_hoisted(&folded_cached_cmp_ok, None, None)
            .expect("folded iter-0 guard `0 < i` with cached `c = l < i; if (c)` must verify");

        // 3. Compound boolean guard `a < b && d < e` cached in `ok` must discharge both conjuncts.
        let compound_cached_ok = jsast::function(
            "compound_cached_ok",
            vec![
                "m".to_owned(),
                "a".to_owned(),
                "b".to_owned(),
                "d".to_owned(),
                "e".to_owned(),
            ],
            vec![
                jsast::lets(vec![("ok".to_owned(), None), ("$hb_0".to_owned(), None)]),
                jsast::if_(
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::Lt, jsast::id("a"), jsast::id("b")),
                        jsast::binary(BinOp::Lt, jsast::id("d"), jsast::id("e")),
                    ),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("$hb_0"),
                        jsast::member(jsast::id("m"), "$b"),
                    )],
                ),
                Stmt::LoopForever(vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("ok"),
                        jsast::binary(
                            BinOp::And,
                            jsast::binary(BinOp::Lt, jsast::id("a"), jsast::id("b")),
                            jsast::binary(BinOp::Lt, jsast::id("d"), jsast::id("e")),
                        ),
                    ),
                    jsast::if_else(
                        jsast::id("ok"),
                        vec![jsast::assign_stmt(
                            AssignTarget::ident("a"),
                            jsast::binary(
                                BinOp::Add,
                                jsast::index(jsast::id("$hb_0"), jsast::id("a")),
                                jsast::num(1.0),
                            ),
                        )],
                        vec![Stmt::Break(None)],
                    ),
                ]),
                jsast::ret(jsast::id("a")),
            ],
        );
        verify_hoisted(&compound_cached_ok, None, None)
            .expect("compound `&&` guard cached in local boolean must verify");

        // 4. Negative: weaker loop condition (`l <= i` vs pre-loop `l < i`) MUST fail.
        let weaker_cmp_bad = jsast::function(
            "weaker_cmp_bad",
            vec!["m".to_owned(), "l".to_owned(), "i".to_owned()],
            vec![
                jsast::lets(vec![("c".to_owned(), None), ("$hb_1".to_owned(), None)]),
                jsast::if_(
                    jsast::binary(BinOp::Lt, jsast::id("l"), jsast::id("i")),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("$hb_1"),
                        jsast::member(jsast::id("m"), "$b"),
                    )],
                ),
                Stmt::LoopForever(vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("c"),
                        jsast::binary(BinOp::Le, jsast::id("l"), jsast::id("i")),
                    ),
                    jsast::if_else(
                        jsast::id("c"),
                        vec![jsast::ret(jsast::index(jsast::id("$hb_1"), jsast::id("l")))],
                        vec![Stmt::Break(None)],
                    ),
                ]),
                jsast::ret(jsast::num(0.0)),
            ],
        );
        let weaker_errs = verify_hoisted(&weaker_cmp_bad, None, None)
            .expect_err("weaker cached comparison `l <= i` must fail for `l < i` guard");
        assert!(weaker_errs.contains(&AstVerifyError::HoistedUseBeforeInit {
            name: "$hb_1".to_owned(),
        }));

        // 5. Negative: mutating `l` between `c = l < i` and `if (c)` MUST fail.
        let mutated_between_bad = jsast::function(
            "mutated_between_bad",
            vec!["m".to_owned(), "l".to_owned(), "i".to_owned()],
            vec![
                jsast::lets(vec![("c".to_owned(), None), ("$hb_1".to_owned(), None)]),
                jsast::if_(
                    jsast::binary(BinOp::Lt, jsast::id("l"), jsast::id("i")),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("$hb_1"),
                        jsast::member(jsast::id("m"), "$b"),
                    )],
                ),
                Stmt::LoopForever(vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("c"),
                        jsast::binary(BinOp::Lt, jsast::id("l"), jsast::id("i")),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("l"),
                        jsast::binary(BinOp::Add, jsast::id("l"), jsast::num(1.0)),
                    ),
                    jsast::if_else(
                        jsast::id("c"),
                        vec![jsast::ret(jsast::index(jsast::id("$hb_1"), jsast::id("l")))],
                        vec![Stmt::Break(None)],
                    ),
                ]),
                jsast::ret(jsast::num(0.0)),
            ],
        );
        let mut_errs = verify_hoisted(&mutated_between_bad, None, None)
            .expect_err("reassignment to `l` before `if (c)` must invalidate guard");
        assert!(mut_errs.contains(&AstVerifyError::HoistedUseBeforeInit {
            name: "$hb_1".to_owned(),
        }));

        // 6. Negative: inverted polarity (`if (!c)` reads `$hb_1`) MUST fail.
        let inverted_bad = jsast::function(
            "inverted_polarity_bad",
            vec!["m".to_owned(), "l".to_owned(), "i".to_owned()],
            vec![
                jsast::lets(vec![("c".to_owned(), None), ("$hb_1".to_owned(), None)]),
                jsast::if_(
                    jsast::binary(BinOp::Lt, jsast::id("l"), jsast::id("i")),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("$hb_1"),
                        jsast::member(jsast::id("m"), "$b"),
                    )],
                ),
                Stmt::LoopForever(vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("c"),
                        jsast::binary(BinOp::Lt, jsast::id("l"), jsast::id("i")),
                    ),
                    jsast::if_else(
                        jsast::not(jsast::id("c")),
                        vec![jsast::ret(jsast::index(jsast::id("$hb_1"), jsast::id("l")))],
                        vec![Stmt::Break(None)],
                    ),
                ]),
                jsast::ret(jsast::num(0.0)),
            ],
        );
        let inv_errs = verify_hoisted(&inverted_bad, None, None)
            .expect_err("reading `$hb_1` under negated `!c` must fail");
        assert!(inv_errs.contains(&AstVerifyError::HoistedUseBeforeInit {
            name: "$hb_1".to_owned(),
        }));
    }

    #[test]
    fn guarded_native_map_set_methods_preserve_hoisted_props_and_fail_closed_when_unguarded() {
        let set_has_guard = |recv: &str| {
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(jsast::id(recv), "constructor"),
                    jsast::id("Set"),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(jsast::id(recv), "has"),
                    jsast::member(jsast::member(jsast::id("Set"), "prototype"), "has"),
                ),
            )
        };

        // 1. Valid: `ast_opt_post` copy-propagated `$gm_0 = h` back to `h.has(g)` inside a
        //    `Set.prototype.has`-guarded fast path (exact `excalidraw` `HashSet::eq` shape).
        let copy_prop_set_has_ok = jsast::function(
            "copy_prop_set_has_ok",
            vec!["f".to_owned(), "h".to_owned(), "d".to_owned()],
            vec![
                jsast::lets(vec![
                    ("c".to_owned(), Some(jsast::num(0.0))),
                    ("g".to_owned(), None),
                    ("$hb_0".to_owned(), None),
                    ("$ho_0".to_owned(), None),
                ]),
                jsast::if_(
                    jsast::binary(
                        BinOp::And,
                        set_has_guard("h"),
                        Expr::Seq(vec![
                            jsast::assign(
                                AssignTarget::ident("$hb_0"),
                                jsast::member(jsast::id("f"), "$b"),
                            ),
                            jsast::assign(
                                AssignTarget::ident("$ho_0"),
                                jsast::member(jsast::id("f"), "$o"),
                            ),
                            Expr::Bool(true),
                        ]),
                    ),
                    vec![Stmt::LoopForever(vec![jsast::if_else(
                        jsast::binary(BinOp::Lt, jsast::id("c"), jsast::id("d")),
                        vec![
                            jsast::assign_stmt(
                                AssignTarget::ident("g"),
                                jsast::index(
                                    jsast::id("$hb_0"),
                                    jsast::binary(BinOp::Add, jsast::id("$ho_0"), jsast::id("c")),
                                ),
                            ),
                            jsast::if_(
                                jsast::method_call(jsast::id("h"), "has", vec![jsast::id("g")]),
                                vec![
                                    jsast::assign_stmt(
                                        AssignTarget::ident("c"),
                                        jsast::binary(BinOp::Add, jsast::id("c"), jsast::num(1.0)),
                                    ),
                                    Stmt::Continue(None),
                                ],
                            ),
                            Stmt::Break(None),
                        ],
                        vec![Stmt::Break(None)],
                    )])],
                ),
                jsast::ret(jsast::id("c")),
            ],
        );
        verify_hoisted(&copy_prop_set_has_ok, None, None)
            .expect("Set.prototype.has-guarded copy-propagated h.has(g) must preserve $hb_0/$ho_0");

        // 2. Valid: `$gm_0 = m` alias after `m.get === Map.prototype.get` guard preserves props.
        let aliased_map_get_ok = jsast::function(
            "aliased_map_get_ok",
            vec!["f".to_owned(), "m".to_owned()],
            vec![
                jsast::lets(vec![("$gm_0".to_owned(), None), ("$hp_0".to_owned(), None)]),
                jsast::if_(
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(jsast::id("m"), "get"),
                            jsast::member(jsast::member(jsast::id("Map"), "prototype"), "get"),
                        ),
                        Expr::Seq(vec![
                            jsast::assign(AssignTarget::ident("$gm_0"), jsast::id("m")),
                            jsast::assign(
                                AssignTarget::ident("$hp_0"),
                                jsast::member(jsast::id("f"), "x"),
                            ),
                            Expr::Bool(true),
                        ]),
                    ),
                    vec![
                        jsast::expr_stmt(jsast::method_call(
                            jsast::id("$gm_0"),
                            "get",
                            vec![jsast::num(1.0)],
                        )),
                        jsast::ret(jsast::id("$hp_0")),
                    ],
                ),
                jsast::ret(jsast::num(0.0)),
            ],
        );
        verify_hoisted(&aliased_map_get_ok, None, None)
            .expect("Map.prototype.get-guarded $gm_0 alias must preserve $hp_0");

        // 3. Negative: unguarded `h.has(g)` (even if receiver is named `$gm_0`!) MUST stale `$hb_0`.
        let unguarded_gm_bad = jsast::function(
            "unguarded_gm_bad",
            vec!["f".to_owned(), "h".to_owned()],
            vec![
                jsast::let_("$gm_0", jsast::id("h")),
                jsast::let_("$hb_0", jsast::member(jsast::id("f"), "$b")),
                jsast::expr_stmt(jsast::method_call(
                    jsast::id("$gm_0"),
                    "has",
                    vec![jsast::num(1.0)],
                )),
                jsast::ret(jsast::index(jsast::id("$hb_0"), jsast::num(0.0))),
            ],
        );
        let unguarded_errs = verify_hoisted(&unguarded_gm_bad, None, None)
            .expect_err("unguarded $gm_0.has() without Set/Map.prototype proof must stale $hb_0");
        assert!(unguarded_errs.iter().any(
            |e| matches!(e, AstVerifyError::StaleHoistedProp { name, .. } if name == "$hb_0")
        ));

        // 4. Negative: overwriting `h.has` or calling a different method (`m.set`) MUST stale `$hp_0`.
        let mutated_method_bad = jsast::function(
            "mutated_method_bad",
            vec!["f".to_owned(), "h".to_owned(), "evil".to_owned()],
            vec![
                jsast::let_("$hp_0", jsast::member(jsast::id("f"), "x")),
                jsast::if_(
                    set_has_guard("h"),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::member(jsast::id("h"), "has"),
                            jsast::id("evil"),
                        ),
                        jsast::expr_stmt(jsast::method_call(
                            jsast::id("h"),
                            "has",
                            vec![jsast::num(1.0)],
                        )),
                        jsast::ret(jsast::id("$hp_0")),
                    ],
                ),
                jsast::ret(jsast::num(0.0)),
            ],
        );
        let mut_m_errs = verify_hoisted(&mutated_method_bad, None, None)
            .expect_err("overwriting h.has must invalidate native method proof");
        assert!(mut_m_errs.iter().any(
            |e| matches!(e, AstVerifyError::StaleHoistedProp { name, .. } if name == "$hp_0")
        ));

        // 5. Negative: shadowed `Set` binding MUST NOT establish native `Set.prototype.has`.
        let shadowed_set_bad = jsast::function(
            "shadowed_set_bad",
            vec!["f".to_owned(), "h".to_owned(), "Set".to_owned()],
            vec![
                jsast::let_("$hp_0", jsast::member(jsast::id("f"), "x")),
                jsast::if_(
                    set_has_guard("h"),
                    vec![
                        jsast::expr_stmt(jsast::method_call(
                            jsast::id("h"),
                            "has",
                            vec![jsast::num(1.0)],
                        )),
                        jsast::ret(jsast::id("$hp_0")),
                    ],
                ),
                jsast::ret(jsast::num(0.0)),
            ],
        );
        let shadow_errs = verify_hoisted(&shadowed_set_bad, None, None)
            .expect_err("shadowed Set parameter must not prove native Set.prototype.has");
        assert!(shadow_errs.iter().any(
            |e| matches!(e, AstVerifyError::StaleHoistedProp { name, .. } if name == "$hp_0")
        ));
    }

    #[test]
    fn pre_cleanup_freshness_proof_allows_slot_folded_fresh_slice_snapshots() {
        // Matches `matrix_diff::patch::apply` / `diff::changes` under `MIRES_DISABLE_PASSES=sroa`:
        // `loop_opt` validly hoists `$hb_0 = s.$b; $hl_0 = s.$l` from a fresh slice literal
        // `s = { $b: lines.buf, $o: 0, $l: lines.len }`, and `fn_opt::slot_fold` then folds `s`
        // away into `$hb_0 = lines.buf; $hl_0 = lines.len;`.
        let pre_cleanup = jsast::function(
            "folded_slice_snapshot",
            vec!["lines".to_owned(), "other".to_owned()],
            vec![
                jsast::lets(vec![
                    ("s".to_owned(), None),
                    ("$hb_0".to_owned(), None),
                    ("$hl_0".to_owned(), None),
                    ("i".to_owned(), None),
                ]),
                jsast::assign_stmt(
                    AssignTarget::ident("s"),
                    jsast::object_of(vec![
                        ("$b", jsast::member(jsast::id("lines"), "buf")),
                        ("$o", jsast::num(0.0)),
                        ("$l", jsast::member(jsast::id("lines"), "len")),
                    ]),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("$hb_0"),
                    jsast::member(jsast::id("s"), "$b"),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("$hl_0"),
                    jsast::member(jsast::id("s"), "$l"),
                ),
                jsast::assign_stmt(AssignTarget::ident("i"), jsast::num(0.0)),
                jsast::while_(
                    jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("$hl_0")),
                    vec![
                        jsast::expr_stmt(jsast::call(
                            jsast::member(jsast::id("__rt"), "nv_grow_one_arr"),
                            vec![jsast::id("other"), jsast::num(4.0), jsast::num(100.0)],
                        )),
                        jsast::expr_stmt(jsast::call(
                            jsast::id("mutating_call"),
                            vec![jsast::index(jsast::id("$hb_0"), jsast::id("i"))],
                        )),
                        jsast::assign_stmt(
                            AssignTarget::ident("i"),
                            jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                        ),
                    ],
                ),
                jsast::ret(jsast::id("$hl_0")),
            ],
        );

        let cfg = VerifyConfig::default();
        let proof = verify_hoisted_freshness_if_present(&pre_cleanup, &cfg, None, None)
            .expect("fresh-slice hoist before slot_fold must verify cleanly")
            .expect("declaration with $hb_0/$hl_0 must mint a freshness proof");

        // Run the actual `fn_opt::run_post_speed_cleanup_if_changed` pass that folds `s` away.
        let mut post_cleanup = pre_cleanup;
        if let Stmt::FunctionDecl { params, body, .. } = &mut post_cleanup {
            super::super::fn_opt::run_post_speed_cleanup_if_changed(params, body, true);
        }
        let printed = jsast::stmt_to_string(&post_cleanup);
        assert!(
            printed.contains("$hb_0 = lines.buf;") && printed.contains("$hl_0 = lines.len;"),
            "expected slot_fold to fold fresh slice literal into $hb_0/$hl_0: {printed}"
        );

        // Without the pre-cleanup proof, `Full` rejects the folded AST because fresh-slice
        // provenance was erased; with `VerifiedPreCleanup(proof)`, it passes cleanly.
        let full_hoisted = HoistedVerifyConfig::default();
        let raw_errs = verify_decl_with_hoisted(&post_cleanup, &cfg, &full_hoisted)
            .expect_err("Full mode without pre-cleanup proof rejects folded lines.buf/lines.len");
        assert!(raw_errs.iter().any(
            |e| matches!(e, AstVerifyError::StaleHoistedProp { name, .. } if name == "$hb_0")
        ));
        let post_hoisted = HoistedVerifyConfig {
            immutable_slices: None,
            readonly_callees: None,
            prop_freshness: HoistedPropFreshness::VerifiedPreCleanup(proof),
        };
        verify_decl_with_hoisted(&post_cleanup, &cfg, &post_hoisted)
            .expect("post-cleanup verification with pre-cleanup proof must pass");

        // Negative 1: an unsound direct `$hb_0 = lines.buf` hoist before cleanup fails to mint.
        let bad_errs = verify_hoisted_freshness_if_present(&post_cleanup, &cfg, None, None)
            .expect_err("unsound direct lines.buf hoist must not mint a freshness proof");
        assert!(bad_errs.iter().any(
            |e| matches!(e, AstVerifyError::StaleHoistedProp { name, .. } if name == "$hb_0")
        ));

        // Negative 2: `VerifiedPreCleanup(proof)` MUST still reject post-cleanup
        // `HoistedUseBeforeInit` and `MissingCounterWriteback` bugs.
        let uninit_after_cleanup = jsast::function(
            "uninit_after_cleanup",
            vec!["c".to_owned()],
            vec![
                jsast::lets(vec![("$hb_0".to_owned(), None)]),
                jsast::if_(
                    jsast::id("c"),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("$hb_0"),
                        jsast::num(1.0),
                    )],
                ),
                jsast::ret(jsast::id("$hb_0")),
            ],
        );
        let uninit_errs = verify_decl_with_hoisted(&uninit_after_cleanup, &cfg, &post_hoisted)
            .expect_err("VerifiedPreCleanup must still enforce HoistedUseBeforeInit");
        assert!(uninit_errs.iter().any(
            |e| matches!(e, AstVerifyError::HoistedUseBeforeInit { name } if name == "$hb_0")
        ));
    }
}
