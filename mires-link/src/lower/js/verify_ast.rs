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

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use mires_jsast::jsast::{
    walk_assign_target, walk_expr, ArrowBody, AssignTarget, BinOp, Expr, Stmt, SwitchCase, Visit,
};
use mires_object::item::JsName;
use mires_runtime::rt_helper::{RtSymbol, ShimHelper};

use super::ast_util::TypedArrayKind;
use super::i64_pair::{
    HELPER_BITS_TO_F64, HELPER_DIV, HELPER_DIVREM, HELPER_F2I, HELPER_F64_TO_BITS, HELPER_HI,
    HELPER_I64_F32, HELPER_MUL, HELPER_MUL_OVF, HELPER_OVF, HELPER_RH, HELPER_RL, HELPER_SDIV,
    HELPER_SDIVREM, HELPER_SREM, HELPER_U64_F32, HELPER_UDIV, HELPER_UDIVREM, HELPER_UREM,
};

/// One invariant violation detected in lowered JavaScript AST.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AstVerifyError {
    DuplicateBinding { name: String, context: String },
    ConstReassignment { name: String },
    InvalidBreak { label: Option<String> },
    InvalidContinue { label: Option<String> },
    UnknownLabel { kind: &'static str, label: String },
    UndeclaredLocalTemp { name: String },
    CrossCallScratchGlobal { name: String, detail: String },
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

/// Verifies a lowered top-level declaration (`Stmt::FunctionDecl`, `Stmt::Const`, etc.).
pub fn verify_decl(decl: &Stmt, cfg: &VerifyConfig<'_>) -> Result<(), Vec<AstVerifyError>> {
    let presence = scan_decl_scratch_presence(decl, cfg);
    let mut verifier = AstVerifier::new(cfg, presence);
    let mut state = FlowScratch::default();
    verifier.check_stmt(decl, &mut state);
    if verifier.errors.is_empty() {
        Ok(())
    } else {
        Err(verifier.errors)
    }
}

struct ScratchPresence {
    mentioned_cfg_spills: BTreeSet<String>,
    has_spill_ref: bool,
    has_i64_scratch: bool,
    has_sentinel_ident: bool,
}

fn scan_decl_scratch_presence(decl: &Stmt, cfg: &VerifyConfig<'_>) -> ScratchPresence {
    struct Scanner<'a> {
        cfg_spills: BTreeSet<&'a str>,
        spills_exact: bool,
        sentinel_err: Option<&'a str>,
        out: ScratchPresence,
    }
    impl Scanner<'_> {
        #[inline]
        fn check_ident(&mut self, name: &str) {
            if name.starts_with('$') {
                if I64Scratch::from_name(name).is_some() {
                    self.out.has_i64_scratch = true;
                }
                if !self.spills_exact && is_default_spill_name(name) {
                    self.out.has_spill_ref = true;
                }
            }
            if !self.cfg_spills.is_empty() && self.cfg_spills.contains(name) {
                self.out.has_spill_ref = true;
                if !self.out.mentioned_cfg_spills.contains(name) {
                    self.out.mentioned_cfg_spills.insert(name.to_owned());
                }
            }
            if self.sentinel_err == Some(name) {
                self.out.has_sentinel_ident = true;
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
        sentinel_err: cfg.sentinel_err,
        out: ScratchPresence {
            mentioned_cfg_spills: BTreeSet::new(),
            has_spill_ref: false,
            has_i64_scratch: false,
            has_sentinel_ident: false,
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

/// Live scratch-global dataflow state along a reachable control-flow path.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct LiveScratch {
    i64: [I64State; I64Scratch::COUNT],
    spills: BTreeMap<String, SpillState>,
    sentinel_proof: BTreeMap<String, SentinelSpillState>,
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
        Self {
            i64,
            spills,
            sentinel_proof,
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

/// Forward dataflow state for compiler scratch globals across control flow.
#[derive(Clone, Debug, Eq, PartialEq)]
enum FlowScratch {
    /// Control flow has unconditionally terminated (`return`, `throw`, `break`, `continue`, or
    /// diverging call); no live scratch state exists.
    Unreachable,
    /// Control flow is reachable with tracked live scratch state.
    Reachable(LiveScratch),
}

impl Default for FlowScratch {
    fn default() -> Self {
        Self::Reachable(LiveScratch::default())
    }
}

impl FlowScratch {
    fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Unreachable, Self::Unreachable) => Self::Unreachable,
            (Self::Unreachable, Self::Reachable(r)) | (Self::Reachable(r), Self::Unreachable) => {
                Self::Reachable(r.clone())
            }
            (Self::Reachable(a), Self::Reachable(b)) => Self::Reachable(a.join(b)),
        }
    }

    fn clobber_for_catch(&self) -> Self {
        match self {
            Self::Unreachable => Self::Unreachable,
            Self::Reachable(live) => Self::Reachable(live.clobber_for_catch()),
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
    sentinel_err: Option<&'a str>,
}

impl ScratchTrack<'_> {
    #[inline]
    const fn enabled(&self) -> bool {
        self.spills.is_some() || self.track_i64
    }
}

struct AstVerifier<'a> {
    known_globals: BTreeSet<&'a str>,
    scratch: ScratchTrack<'a>,
    scopes: Vec<BTreeMap<String, BindingKind>>,
    controls: Vec<ControlFrame>,
    errors: Vec<AstVerifyError>,
    emit_errors: bool,
    next_call_id: u32,
}

impl<'a> AstVerifier<'a> {
    fn new(cfg: &VerifyConfig<'a>, presence: ScratchPresence) -> Self {
        let spills = if presence.has_spill_ref {
            Some(if cfg.spills_exact {
                SpillMatcher::Exact(presence.mentioned_cfg_spills)
            } else {
                SpillMatcher::ExactOrDefault(presence.mentioned_cfg_spills)
            })
        } else {
            None
        };
        let track_i64 = presence.has_i64_scratch;
        let sentinel_err = if (spills.is_some() || track_i64) && presence.has_sentinel_ident {
            cfg.sentinel_err
        } else {
            None
        };
        Self {
            known_globals: cfg.known_globals.clone(),
            scratch: ScratchTrack {
                spills,
                track_i64,
                sentinel_err,
            },
            scopes: Vec::new(),
            controls: Vec::new(),
            errors: Vec::new(),
            emit_errors: true,
            next_call_id: 1,
        }
    }

    #[inline]
    fn track_scratch(&self) -> bool {
        self.scratch.enabled()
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
        // Optional enclosing name scope so self-recursion resolves without colliding with params.
        if let Some(name) = fn_name {
            self.push_scope();
            if let Some(scope) = self.scopes.last_mut() {
                scope.insert(name.to_owned(), BindingKind::Func);
            }
        }
        self.push_scope();
        for param in params {
            self.declare(param, BindingKind::Param, "parameter list");
        }
        let mut fn_state = FlowScratch::default();
        self.check_block_stmts(body, &mut fn_state);
        self.pop_scope();
        if fn_name.is_some() {
            self.pop_scope();
        }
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
            }
            Stmt::Lets(decls) => {
                for (name, init) in decls {
                    let proof = init
                        .as_ref()
                        .and_then(|expr| self.check_rhs_for_sentinel(expr, state));
                    self.declare(name, BindingKind::Let, "block");
                    self.update_local_sentinel_proof(name, proof, state);
                }
            }
            Stmt::Const(name, init) => {
                let proof = self.check_rhs_for_sentinel(init, state);
                self.declare(name, BindingKind::Const, "block");
                self.update_local_sentinel_proof(name, proof, state);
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
                if self.track_scratch() {
                    *state = FlowScratch::Unreachable;
                }
            }
            Stmt::Throw(expr) => {
                self.check_expr(expr, state);
                if self.track_scratch() {
                    *state = FlowScratch::Unreachable;
                }
            }
            Stmt::If(test, then_body, else_body) => {
                self.check_expr(test, state);
                if !self.track_scratch() {
                    self.check_scoped_block(then_body, state);
                    if let Some(eb) = else_body {
                        self.check_scoped_block(eb, state);
                    }
                } else {
                    let (mut then_state, mut else_state) =
                        self.refine_branch_for_sentinel(test, state);
                    self.check_scoped_block(then_body, &mut then_state);
                    if let Some(eb) = else_body {
                        self.check_scoped_block(eb, &mut else_state);
                    }
                    *state = then_state.join(&else_state);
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
                    let mut try_state = state.clone();
                    self.check_scoped_block(body, &mut try_state);
                    let mut catch_state = pre_catch.join(&try_state.clobber_for_catch());
                    self.push_scope();
                    self.declare(binding, BindingKind::Catch, "catch clause");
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
        // When the declaration references neither spill registers nor `i64` scratch globals,
        // dataflow state cannot affect any check; verify in one O(AST) pass without fixpoint
        // re-walks.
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

        // Tentative iteration 0 with `saved_emit`: if header state and known spill set are
        // unchanged across the backedges, the fixpoint converged immediately and we avoid
        // repeating the entire loop subtree (turning O(2^D) converged nested loops into O(AST)).
        let mut body_state = pre_loop.clone();
        let cond_exit = if let Some(cond_expr) = cond {
            self.check_expr(cond_expr, &mut body_state);
            Some(body_state.clone())
        } else {
            None
        };
        self.controls
            .push(ControlFrame::loop_(label.map(ToOwned::to_owned)));
        self.check_scoped_block(body, &mut body_state);
        let frame = self.controls.pop().expect("balanced control stack");
        let mut next_header = pre_loop.join(&body_state);
        if let ControlKind::Loop {
            continue_states, ..
        } = &frame.kind
        {
            for cs in continue_states {
                next_header = next_header.join(cs);
            }
        }
        let cur_spill_names_len = self.scratch.spills.as_ref().map_or(0, |s| s.names().len());
        if next_header == pre_loop && cur_spill_names_len == saved_spill_names_len {
            let mut exit_state = cond_exit.unwrap_or(FlowScratch::Unreachable);
            for bs in &frame.break_states {
                exit_state = exit_state.join(bs);
            }
            *state = exit_state;
            return;
        }

        // Backedge changed header state (or discovered a new spill name); discard tentative
        // errors from iteration 0, finish dry-run fixpoint, and run the final verifying pass.
        self.errors.truncate(saved_errors_len);
        self.emit_errors = false;
        let mut header_state = next_header;
        if header_state != pre_loop {
            for _ in 1..4 {
                // Reset call IDs on each iteration so identical call sites get stable ProducerIds.
                self.next_call_id = saved_call_id;
                let mut iter_state = header_state.clone();
                if let Some(cond_expr) = cond {
                    self.check_expr(cond_expr, &mut iter_state);
                }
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
        let mut body_state = header_state;
        let cond_exit = if let Some(cond_expr) = cond {
            self.check_expr(cond_expr, &mut body_state);
            Some(body_state.clone())
        } else {
            None
        };
        self.controls
            .push(ControlFrame::loop_(label.map(ToOwned::to_owned)));
        self.check_scoped_block(body, &mut body_state);
        let frame = self.controls.pop().expect("balanced control stack");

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
                if let Some(frame) = self
                    .controls
                    .iter_mut()
                    .rev()
                    .find(|f| f.accepts_unlabeled_break())
                {
                    if track {
                        frame.break_states.push(state.clone());
                    }
                } else {
                    self.record_error(AstVerifyError::InvalidBreak { label: None });
                }
            }
            Some(target) => {
                if let Some(frame) = self
                    .controls
                    .iter_mut()
                    .rev()
                    .find(|f| f.label() == Some(target))
                {
                    if track {
                        frame.break_states.push(state.clone());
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
                if let Some(continue_states) = self
                    .controls
                    .iter_mut()
                    .rev()
                    .find_map(ControlFrame::continue_states_mut)
                {
                    if track {
                        continue_states.push(state.clone());
                    }
                } else {
                    self.record_error(AstVerifyError::InvalidContinue { label: None });
                }
            }
            Some(target) => {
                if let Some(frame) = self
                    .controls
                    .iter_mut()
                    .rev()
                    .find(|f| f.label() == Some(target))
                {
                    if let Some(continue_states) = frame.continue_states_mut() {
                        if track {
                            continue_states.push(state.clone());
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
        if !self.is_lexically_bound(name)
            && !self.known_globals.contains(name)
            && is_compiler_local_temp(name)
        {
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
            Expr::Member(obj, _) => {
                self.check_expr(obj, state);
            }
            Expr::Index(obj, idx) => {
                self.check_expr(obj, state);
                self.check_expr(idx, state);
            }
            Expr::Unary(_, inner) => {
                self.check_expr(inner, state);
            }
            Expr::Binary(op, lhs, rhs) => {
                self.check_expr(lhs, state);
                if matches!(op, BinOp::And | BinOp::Or) && self.track_scratch() {
                    let mut rhs_state = state.clone();
                    self.check_expr(rhs, &mut rhs_state);
                    *state = state.join(&rhs_state);
                } else {
                    self.check_expr(rhs, state);
                }
            }
            Expr::Cond(test, cons, alt) => {
                self.check_expr(test, state);
                if !self.track_scratch() {
                    self.check_expr(cons, state);
                    self.check_expr(alt, state);
                } else {
                    let (mut cons_state, mut alt_state) =
                        self.refine_branch_for_sentinel(test, state);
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
                } else {
                    self.check_assign_target_subexprs(lhs, state);
                    self.check_expr(rhs, state);
                }
            }
            Expr::CompoundAssign(_, lhs, rhs) => {
                if let AssignTarget::Ident(name) = lhs {
                    self.check_ident_read(name, state);
                    self.check_expr(rhs, state);
                    self.check_ident_write(name, false, state);
                } else {
                    self.check_assign_target_subexprs(lhs, state);
                    self.check_expr(rhs, state);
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
                self.apply_call_effect(callee, false, state);
            }
            Expr::New(callee, args) => {
                self.check_expr(callee, state);
                for arg in args {
                    self.check_expr(arg.expr(), state);
                }
                self.apply_call_effect(callee, true, state);
            }
        }
    }

    fn apply_call_effect(&mut self, callee: &Expr, is_new: bool, state: &mut FlowScratch) {
        if !self.track_scratch() || matches!(state, FlowScratch::Unreachable) {
            return;
        }
        if is_diverging_call(callee, is_new, &self.scopes) {
            *state = FlowScratch::Unreachable;
            return;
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
            self.check_expr(test, state);
            let (mut cons_state, mut alt_state) = self.refine_branch_for_sentinel(test, state);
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
/// (e.g. `$t0`, `$s1`, `$v2`, `$p0`, `$a0`, `$c0`, `$sw0`, `$mc0`, `$hz_0`, `$he_0`, `$loc`).
fn is_compiler_local_temp(name: &str) -> bool {
    if name == "$loc" {
        return true;
    }
    let Some(rest) = name.strip_prefix('$') else {
        return false;
    };
    // Exclude known module-level globals and Rust-mangled item names (`$__mires_*`, `$BI_*`,
    // `$hc*`, `$ur*`, `$es_h*`, `$ol_*`, `$mires_*`, `$se`, `$r1`, `$LT$...`, `...$h<16hex>`).
    if rest.starts_with("__mires_")
        || rest.starts_with("BI_")
        || rest.starts_with("BI$")
        || rest.starts_with("hc")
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
        "hz_", "he_", "sw", "mc", "ms", "ta", "te", "to", "fp", "fa", "fl", "fr", "nl", "nr", "t",
        "s", "v", "p", "a", "c", "k", "b", "e", "i", "l",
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
}
