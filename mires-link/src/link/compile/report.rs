//! Compile-pipeline telemetry accounting and JSON serialization embedded in `js-opt-report`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::item::JsName;
use crate::jir::decline::Decline;
use crate::jir::summary::ItemClass;
use mires_object::ident::push_json_string as push_string;

/// The schema of the `jir_lane` telemetry payload embedded in `js-opt-report`.
const LANE_TELEMETRY_SCHEMA: u32 = 19;

/// Whether the JIR lowering succeeded or was declined.
#[derive(Clone, Debug)]
pub(crate) enum LaneDisposition {
    /// Lowered and installed on the JIR lane.
    Jir {
        /// The bytes the JIR lowering printed.
        bytes_jir: usize,
        /// The bytes the item takes printed compact (`jsast::Style::Compact`) with its locals
        /// shortened (`minify::shorten_locals_for_measurement`), always measured.
        bytes_min: usize,
        /// Whether the lowering reaches the same linkable set as the initial summary `refs`.
        refs_equal: bool,
    },
    /// Declined during lowering or refused during installation (hard link error).
    Declined { decline: Decline, refs_equal: bool },
}

/// What the driver did with one item it offered to the lowerer.
#[derive(Clone, Debug)]
pub(crate) struct LaneOutcome {
    pub name: JsName,
    pub class: ItemClass,
    pub disposition: LaneDisposition,
    /// The item's alloc-site accounting as JSON, when the analysis ran.
    pub alloc_json: Option<String>,
    /// Fresh literals in the final lowered JavaScript AST.
    pub js_alloc_json: Option<String>,
    /// Exact slice-adapter loops verified on the optimizer's working function.
    pub host_args: crate::opt::host_args::HostArgsStats,
    pub slice_iterator_would_lower: u32,
    /// Those loops retained in the item's final emitted lowering.
    pub slice_iterator_final_emitted: u32,
}

impl LaneOutcome {
    pub(crate) fn status_str(&self) -> &'static str {
        match self.disposition {
            LaneDisposition::Jir { .. } => "jir",
            LaneDisposition::Declined { .. } => "declined",
        }
    }

    pub(crate) fn is_jir(&self) -> bool {
        matches!(self.disposition, LaneDisposition::Jir { .. })
    }

    pub(crate) fn decline(&self) -> Option<&Decline> {
        match &self.disposition {
            LaneDisposition::Jir { .. } => None,
            LaneDisposition::Declined { decline, .. } => Some(decline),
        }
    }

    pub(crate) fn refs_equal(&self) -> bool {
        match self.disposition {
            LaneDisposition::Jir { refs_equal, .. }
            | LaneDisposition::Declined { refs_equal, .. } => refs_equal,
        }
    }

    pub(crate) fn bytes_jir(&self) -> usize {
        match self.disposition {
            LaneDisposition::Jir { bytes_jir, .. } => bytes_jir,
            LaneDisposition::Declined { .. } => 0,
        }
    }

    pub(crate) fn bytes_min(&self) -> usize {
        match self.disposition {
            LaneDisposition::Jir { bytes_min, .. } => bytes_min,
            LaneDisposition::Declined { .. } => 0,
        }
    }
}

/// How many items each pass changed.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PassCounts {
    pub(super) sroa: usize,
    pub(super) ast_dce: usize,
    pub(super) inline: usize,
    pub(super) devirt: usize,
}

/// The sidecar's `passes` block: how many items each pass changed under `js-opt=on`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Passes {
    pub(super) applied: PassCounts,
}

/// The O group's whole-map accounting for the sidecar's optimizer blocks.
#[derive(Clone, Debug, Default)]
pub(crate) struct OGroup {
    /// How many bodies got an effects summary, how many the post-group revalidation confirmed,
    /// and how many sit at top (unusable) after it.
    pub(super) summaries_items: u32,
    pub(super) summaries_validated: u32,
    pub(super) summaries_top: u32,
    pub(super) inline: crate::opt::inline::InlineStats,
    pub(super) devirt: crate::opt::devirtualize::DevirtStats,
    /// The items the group's own dce run changed (the pure-call deletions ride it).
    pub(super) dce_items: BTreeSet<JsName>,
    /// Witnesses the group's dce runs recorded and failed (inline/devirt carry their own).
    pub(super) witnesses_recorded: u32,
    pub(super) witnesses_failed: u32,
}

/// Canonical algebraic representation choice replacing `"baseline"` string sentinels paired with
/// `decline: Option<String>`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum ReprChoice {
    /// Remained on baseline representation with the recorded decline reason.
    Baseline(String),
    /// Committed to the named native carrier (e.g. `"native-box"`, `"native-map"`, `"native-set"`).
    Native(String),
}

impl ReprChoice {
    /// Returns the sidecar `"chosen"` string (`"baseline"` for [`Self::Baseline`]).
    #[inline]
    pub(crate) fn chosen_str(&self) -> &str {
        match self {
            Self::Baseline(_) => "baseline",
            Self::Native(carrier) => carrier.as_str(),
        }
    }

    /// Returns the sidecar `"decline"` string for [`Self::Baseline`], or `None` for [`Self::Native`].
    #[inline]
    pub(crate) fn decline_str(&self) -> Option<&str> {
        match self {
            Self::Baseline(reason) => Some(reason.as_str()),
            Self::Native(_) => None,
        }
    }

    /// Whether this choice committed to a native representation.
    #[inline]
    pub(crate) const fn is_native(&self) -> bool {
        matches!(self, Self::Native(_))
    }
}

/// One region's row in the sidecar's `repr.decisions` list: what the solver chose for it.
///
/// Emits `{subject, family, chosen, alternatives, decline?}`. A committed region has no
/// `decline`; a candidate that stayed baseline names the [`Decline`] code (with its numbers,
/// for `cost.no-improvement`) that stopped it.
#[derive(Clone, Debug, Default)]
pub(crate) struct ReprDecision {
    /// The region, named by its representative value: `<item>/v<id>`.
    pub subject: String,
    /// The solve family that decided it: `carrier`, `vec`, or `string`.
    pub family: String,
    /// The carrier the region ended on.
    pub chosen: String,
    /// The carriers the family offered it, the chosen one included.
    pub alternatives: Vec<String>,
    /// Why a not-committed region was stopped, as the decline code plus its numbers.
    pub decline: Option<String>,
    /// Items containing values in the region. Internal final-reachability accounting only.
    pub items: BTreeSet<JsName>,
}

impl ReprDecision {
    /// Constructs a committed native [`ReprDecision`] (`decline: None`).
    pub(crate) fn committed(
        subject: String,
        family: &str,
        carrier: &str,
        alternatives: Vec<String>,
        items: BTreeSet<JsName>,
    ) -> Self {
        Self::from_choice(
            subject,
            family,
            ReprChoice::Native(carrier.to_owned()),
            alternatives,
            items,
        )
    }

    /// Constructs a declined baseline [`ReprDecision`] (`chosen: "baseline"`, `decline: Some(..)`).
    pub(crate) fn declined(
        subject: String,
        family: &str,
        reason: String,
        alternatives: Vec<String>,
        items: BTreeSet<JsName>,
    ) -> Self {
        Self::from_choice(
            subject,
            family,
            ReprChoice::Baseline(reason),
            alternatives,
            items,
        )
    }

    /// Constructs a [`ReprDecision`] from an algebraic [`ReprChoice`], guaranteeing `"baseline"`
    /// and `decline` stay in lockstep.
    fn from_choice(
        subject: String,
        family: &str,
        choice: ReprChoice,
        alternatives: Vec<String>,
        items: BTreeSet<JsName>,
    ) -> Self {
        let chosen = choice.chosen_str().to_owned();
        let decline = choice.decline_str().map(str::to_owned);
        Self {
            subject,
            family: family.to_owned(),
            chosen,
            alternatives,
            decline,
            items,
        }
    }

    /// Projects this decision's `(chosen, decline)` into its canonical [`ReprChoice`].
    pub(crate) fn choice(&self) -> ReprChoice {
        match &self.decline {
            Some(reason) => ReprChoice::Baseline(reason.clone()),
            None if self.chosen == "baseline" => ReprChoice::Baseline(String::new()),
            None => ReprChoice::Native(self.chosen.clone()),
        }
    }

    /// Whether this decision committed to a non-baseline native carrier.
    #[inline]
    pub(crate) fn is_committed(&self) -> bool {
        self.choice().is_native()
    }

    /// Demotes a committed native decision back to [`ReprChoice::Baseline`] with `reason`.
    pub(crate) fn rollback_to_baseline(&mut self, reason: &str) {
        if self.is_committed() {
            let rolled = ReprChoice::Baseline(reason.to_owned());
            self.chosen = rolled.chosen_str().to_owned();
            self.decline = rolled.decline_str().map(str::to_owned);
        }
    }
}

/// The sidecar's `repr` block: whole-program representation plan accounting.
#[derive(Clone, Debug, Default)]
pub(crate) struct ReprBlock {
    pub families: u32,
    pub candidates: u32,
    pub legal: u32,
    pub cost_positive: u32,
    pub committed: u32,
    pub planned: u32,
    pub applied: u32,
    pub decisions: Vec<ReprDecision>,
    pub bytes_before: u64,
    pub bytes_after: u64,
    pub emits: bool,
}

impl ReprBlock {
    /// The block as sidecar JSON.
    fn render(&self, out: &mut String) {
        let emitted_bytes = if self.emits {
            self.bytes_after
        } else {
            self.bytes_before
        };
        let _ = write!(
            out,
            "{{\"families\":{},\"planned\":{{\"candidates\":{},\"legal\":{},\"would_commit\":{}}},\
             \"validated\":{{\"cost_positive\":{},\"would_commit\":{},\"bytes_before\":{},\"bytes_after\":{}}},\
             \"final_emitted\":{{\"applied\":{},\"bytes\":{}}},\"decisions\":[",
            self.families,
            self.candidates,
            self.legal,
            self.planned,
            self.cost_positive,
            self.committed,
            self.bytes_before,
            self.bytes_after,
            self.applied,
            emitted_bytes,
        );
        for (index, decision) in self.decisions.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            out.push_str("{\"subject\":");
            push_string(out, &decision.subject);
            out.push_str(",\"family\":");
            push_string(out, &decision.family);
            out.push_str(",\"chosen\":");
            push_string(out, &decision.chosen);
            out.push_str(",\"alternatives\":[");
            for (position, alternative) in decision.alternatives.iter().enumerate() {
                if position > 0 {
                    out.push(',');
                }
                push_string(out, alternative);
            }
            out.push_str("],\"decline\":");
            match &decision.decline {
                Some(decline) => push_string(out, decline),
                None => out.push_str("null"),
            }
            out.push('}');
        }
        out.push_str("]}");
    }

    /// Recomputes the applied count from the final reachable item set.
    fn retain_reachable(&mut self, reachable: &BTreeSet<&JsName>) {
        if !self.emits {
            self.applied = 0;
            return;
        }
        self.applied = self
            .decisions
            .iter()
            .filter(|decision| {
                decision.is_committed()
                    && decision.items.iter().any(|item| reachable.contains(item))
            })
            .count() as u32;
    }
}

/// Active `HostUtf16` string representation scope produced by the JIR lane for link-time facades.
#[derive(Clone, Debug, Default)]
pub(crate) enum LaneHostStrMode {
    #[default]
    Off,
    WholeProgram,
    Partitioned(std::collections::BTreeSet<JsName>),
}

impl LaneHostStrMode {
    pub(crate) fn is_active(&self) -> bool {
        !matches!(self, Self::Off)
    }

    pub(crate) fn is_host_utf16(&self, name: &JsName) -> bool {
        match self {
            Self::Off => false,
            Self::WholeProgram => true,
            Self::Partitioned(items) => items.contains(name),
        }
    }
}

/// Everything one lane pass decided, in name order.
#[derive(Clone, Debug, Default)]
pub(crate) struct LaneRun {
    pub(super) outcomes: BTreeMap<JsName, LaneOutcome>,
    pub(super) passes: Passes,
    /// The O group's accounting; all zero when the group did not run.
    pub(super) o: OGroup,
    /// Bounds-check asserts the range pass removed, summed over the items.
    pub(super) range_asserts: u64,
    /// Aligned slice-prefix comparisons the range pass folded, summed over the items.
    pub(super) range_comparisons: u64,
    /// Witnesses recorded and failed, the per-item passes and the O group together.
    pub(super) witnesses_recorded: u64,
    pub(super) witnesses_failed: u64,
    /// The flat-call ABI plan as JSON, when one was made.
    pub(super) abi_json: Option<String>,
    /// The representation plan's accounting, when its analysis ran (`None` renders as
    /// `"repr":null`).
    pub(super) repr: Option<ReprBlock>,
    /// How many times the run restarted with an empty ABI plan. See [`super::run`].
    pub(super) plan_retries: u32,
    /// Whether the lane added items to the table (the `$rN` spill registers), which is what makes
    /// the link step walk reachability again.
    pub(super) added_items: bool,
    /// Whole-program lazy byte-view policy.
    pub(super) byte_views: crate::analysis::byte_views::ByteViewPlan,
    /// Whole-program finalized heap plan (single source of truth for `native_vec_enabled` and
    /// `fat_str`, needed by `link.rs::js_export_facades`).
    pub(super) heap: crate::analysis::heap::HeapPlan,
    /// Whole-program or partitioned `HostUtf16` string scope for link-time boundary facades.
    pub(super) host_str_mode: LaneHostStrMode,
    /// Whole-program React memoization & Direct-DOM island report, when React passes ran.
    pub(super) react_report: Option<mires_jsast::artifact::ReactArtifactReport>,
}

impl LaneRun {
    /// Whole-program finalized heap plan for link-time boundary facades.
    pub(crate) fn heap(&self) -> &crate::analysis::heap::HeapPlan {
        &self.heap
    }

    /// Whether universal flat `Vec<T, Global>` representation was active.
    pub(crate) fn native_vec_enabled(&self) -> bool {
        self.heap.native_vec_enabled
    }

    /// Whether selective `&str` pointer/offset provenance promoted `&str` to `{ $b, $o, $l }`.
    pub(crate) fn fat_str(&self) -> bool {
        self.heap.fat_str
    }

    /// Effective `StrWireRepr` for an exported function `name` at link-time facade generation.
    pub(crate) fn str_repr_for(&self, name: &JsName) -> crate::lower::StrWireRepr {
        if self.heap.fat_str {
            return crate::lower::StrWireRepr::FatSlice;
        }
        if self.host_str_mode.is_host_utf16(name) {
            crate::lower::StrWireRepr::HostUtf16
        } else {
            crate::lower::StrWireRepr::Bytes
        }
    }

    /// Active `HostUtf16` mode for link-time converter synthesis.
    pub(crate) fn host_str_mode(&self) -> &LaneHostStrMode {
        &self.host_str_mode
    }

    /// Total optimizer witnesses recorded across per-item passes and O-group passes.
    pub(crate) fn witnesses_recorded(&self) -> u64 {
        self.witnesses_recorded
    }

    /// Total optimizer witnesses that failed independent verification.
    pub(crate) fn witnesses_failed(&self) -> u64 {
        self.witnesses_failed
    }

    /// Number of offered items the lowerer declined.
    pub(crate) fn declined_count(&self) -> usize {
        self.outcomes
            .values()
            .filter(|outcome| !outcome.is_jir())
            .count()
    }

    /// The row for `name`, when offered to the JIR lane.
    #[cfg(test)]
    pub(crate) fn outcome(&self, name: &JsName) -> Option<&LaneOutcome> {
        self.outcomes.get(name)
    }

    /// Whole-program React optimization report, when React memoization/island passes ran.
    pub(crate) fn react_report(&self) -> Option<&mires_jsast::artifact::ReactArtifactReport> {
        self.react_report.as_ref()
    }

    /// Representation-plan accounting, when native-type lowering ran.
    pub(crate) fn repr(&self) -> Option<&ReprBlock> {
        self.repr.as_ref()
    }

    /// Drops the rows of items that are no longer in the program.
    ///
    /// `link_dedup` runs after the lane and merges duplicates, so an item the lane lowered can
    /// stop being printed under its own name. The sidecar describes the program that came out.
    pub(crate) fn retain_reachable(&mut self, reachable: &[JsName]) {
        let live: BTreeSet<&JsName> = reachable.iter().collect();
        self.outcomes.retain(|name, _| live.contains(name));
        if let Some(repr) = &mut self.repr {
            repr.retain_reachable(&live);
        }
    }

    /// `js-str=bytes` moved the lowered body of an export to `to` and put a facade under its
    /// name (`link.rs::byte_string_facades`); the outcome follows the body.
    pub(crate) fn rename(&mut self, from: &JsName, to: &JsName) {
        if let Some(mut outcome) = self.outcomes.remove(from) {
            outcome.name = to.clone();
            self.outcomes.insert(to.clone(), outcome);
        }
    }

    /// Whether the lane added items to the program, so the link step re-walks reachability.
    pub(crate) fn added_items(&self) -> bool {
        self.added_items
    }

    /// Whether the program requires `__rt._bv_enable` wide/in-place-retyped byte-view proxies.
    ///
    /// Returns `false` for [`crate::analysis::byte_views::ByteViewPlan::RawByteInitialized`],
    /// where 1-byte dereferences still keep split-block/`write_byte` guards while `_bv_enable` is
    /// omitted.
    pub(crate) fn wide_byte_views(&self) -> bool {
        self.byte_views.needs_bv_enable()
    }

    /// Whole-program World-2 linear ArrayBuffer / mixed-region heap mode.
    pub(crate) fn world2_mode(&self) -> crate::analysis::heap::World2Mode {
        self.heap.world2_mode
    }

    /// Whether any item the lane printed reaches something other than what its baseline reached.
    ///
    /// The driver accepts a lowering with fewer linkable references than the baseline's — that
    /// is what a folded branch looks like — and one that names something the walk already
    /// prepared. Either way the `refs` the reachability walk ran on are no longer the item's, so
    /// the link step walks again: without that, an item nothing calls any more stays in the
    /// program.
    pub(crate) fn references_changed(&self) -> bool {
        self.outcomes
            .values()
            .any(|outcome| outcome.is_jir() && !outcome.refs_equal())
    }

    /// `<out>.lane.json`: what each offered item did, sorted by name.
    pub(crate) fn render(&self) -> String {
        let mut out = String::with_capacity(128 * self.outcomes.len() + 128);
        let slice_iterator_would_lower: u64 = self
            .outcomes
            .values()
            .map(|outcome| u64::from(outcome.slice_iterator_would_lower))
            .sum();
        let slice_iterator_final_emitted: u64 = self
            .outcomes
            .values()
            .map(|outcome| u64::from(outcome.slice_iterator_final_emitted))
            .sum();
        let _ = write!(out, "{{\"schema\":{LANE_TELEMETRY_SCHEMA},\"lane\":\"jir\"");
        let _ = write!(
            out,
            ",\"declined_count\":{},\"passes\":{{\
             \"applied\":{{\"sroa\":{},\"ast_dce\":{},\"inline\":{},\"devirt\":{}}}}},\
             \"summaries\":{{\"items\":{},\"validated\":{},\"top\":{}}},\
             \"inline\":{{\"applied\":{},\"cross_object_applied\":{},\"declined\":{},\"declined_budget\":{},\"bytes_before\":{},\
             \"bytes_after\":{}}},\
             \"devirt\":{{\"applied\":{}}},\
             \"range\":{{\"asserts_removed\":{},\"comparisons_folded\":{}}},\
             \"slice_iter\":{{\"would_lower\":{},\"final_emitted\":{}}},\
             \"witnesses\":{{\"recorded\":{},\"failed\":{}}},\
             \"plan_retries\":{},\"abi\":{},\"repr\":",
            self.declined_count(),
            self.passes.applied.sroa,
            self.passes.applied.ast_dce,
            self.passes.applied.inline,
            self.passes.applied.devirt,
            self.o.summaries_items,
            self.o.summaries_validated,
            self.o.summaries_top,
            self.o.inline.applied,
            self.o.inline.cross_object_applied,
            self.o.inline.declines_json(),
            self.o.inline.declined_budget,
            self.o.inline.bytes_before,
            self.o.inline.bytes_after,
            self.o.devirt.applied,
            self.range_asserts,
            self.range_comparisons,
            slice_iterator_would_lower,
            slice_iterator_final_emitted,
            self.witnesses_recorded,
            self.witnesses_failed,
            self.plan_retries,
            self.abi_json.as_deref().unwrap_or("null"),
        );
        match &self.repr {
            Some(repr) => repr.render(&mut out),
            None => out.push_str("null"),
        }
        out.push_str(",\"react\":");
        match self.react_report.as_ref().and_then(|r| r.to_json_string()) {
            Some(json) => out.push_str(&json),
            None => out.push_str("null"),
        }
        out.push_str(",\"items\":[");
        for (index, outcome) in self.outcomes.values().enumerate() {
            if index > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            push_string(&mut out, outcome.name.as_str());
            out.push_str(",\"class\":[");
            for (position, name) in outcome.class.names().iter().enumerate() {
                if position > 0 {
                    out.push(',');
                }
                push_string(&mut out, name);
            }
            out.push_str("],\"lane\":");
            push_string(&mut out, outcome.status_str());
            out.push_str(",\"decline\":");
            match outcome.decline() {
                Some(decline) => push_string(&mut out, decline.code()),
                None => out.push_str("null"),
            }
            let _ = write!(
                out,
                ",\"refs_equal\":{},\"bytes_jir\":{},\"bytes_min\":{},\
                 \"slice_iter\":{{\"would_lower\":{},\"final_emitted\":{}}},\
                 \"host_args\":{},\"alloc\":{},\"js_alloc\":{}}}",
                outcome.refs_equal(),
                outcome.bytes_jir(),
                outcome.bytes_min(),
                outcome.slice_iterator_would_lower,
                outcome.slice_iterator_final_emitted,
                outcome.host_args.to_json(),
                outcome.alloc_json.as_deref().unwrap_or("null"),
                outcome.js_alloc_json.as_deref().unwrap_or("null"),
            );
        }
        out.push(']');
        if crate::profile::enabled() {
            let _ = write!(out, ",\"cost_profile\":{}", crate::profile::json());
        }
        out.push_str("}\n");
        out
    }
}
