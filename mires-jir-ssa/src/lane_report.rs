//! The lane report: one line per item saying what the JIR lane could own.
//!
//! `-Cllvm-args=js-lane-report=<path>` makes the link step write this file. It answers the one
//! question the coverage gate asks — *how many bytes of the program does the JIR lane own, and what
//! is the reason for every byte it does not* — and it answers it per item, so a regression names
//! the items that caused it.
//!
//! The shape is fixed by `scripts/jir-coverage.sh`, which reads it:
//!
//! ```json
//! {"schema":1,"items":[{"name":"core$fmt$write","bytes":412,"availability":"available",
//!                       "decline":null,"class":["refs","unwind"],"lane":"jir"}]}
//! ```
//!
//! `availability` is one of `available`, `semantic`, `unavailable` — the same three words v1's
//! optimizer report used, so the script reads either file the same way. `decline` is a
//! [`Decline::code`], the stable machine key, and is `null` exactly when the item is `available`.
//! `bytes` is what a size report attributes to the item today (its printed text) so the numbers
//! add up to the program. `lane` is which lowering printed the item: `baseline` when the lane
//! driver did not run or did not offer the item to the lowerer, `jir` when the JIR lane printed
//! it, `fallback` when the lowerer declined and the baseline text shipped instead.
//!
//! The file is deterministic: items are sorted by name, the keys are in a fixed order, and nothing
//! about the writer depends on iteration order or on a hash seed. Two links of one program produce
//! two byte-identical reports.

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

use rcgjs_object::jir::decline::Decline;
use rcgjs_object::jir::summary::{ItemClass, ItemSummary, SummaryPayload};

pub use rcgjs_object::ident::push_json_string as push_string;

/// The schema of the document this module writes. Bumped when a key changes meaning; a new key
/// that a reader may ignore does not bump it.
pub const LANE_REPORT_SCHEMA: u32 = 1;

/// How much of an item the JIR lane owns.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LaneAvailability {
    /// The lane produced the item's JavaScript.
    Available,
    /// The lane understands the item's body but did not produce its JavaScript: the body is
    /// available for analysis (call summaries, escape facts, representation decisions) while the
    /// printed baseline text is still what ships. This is the state the shadow lane is in for most
    /// of Phase 1, and it is counted separately because it is the population Phase 2 converts.
    Semantic,
    /// The lane has nothing: `decline` says why.
    Unavailable,
}

impl LaneAvailability {
    /// The word the report writes and `jir-coverage.sh` matches on.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Available => "available",
            Self::Semantic => "semantic",
            Self::Unavailable => "unavailable",
        }
    }
}

/// Which lowering printed an item.
///
/// Distinct from [`LaneAvailability`], which says what the lane *could* own: an item can be
/// `Semantic` (it has a body) and still be printed from the baseline because its class is not
/// promoted, which is [`ItemLane::Baseline`], not [`ItemLane::Fallback`]. `Fallback` is reserved
/// for the item the lowerer was asked about and declined, which is the number a promotion round
/// drives to zero.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ItemLane {
    /// The lane driver did not lower this item: no lane ran, or its class is not promoted.
    #[default]
    Baseline,
    /// The JIR lane produced the printed text.
    Jir,
    /// The lowerer was offered the item and declined; `decline` says why.
    Fallback,
}

impl ItemLane {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Jir => "jir",
            Self::Fallback => "fallback",
        }
    }
}

/// What the JIR lane owns and which lowering printed one item.
///
/// Encodes the four legal combinations of `(availability, decline, lane)` so contradictory rows
/// (such as `"available"` paired with `"baseline"` or carrying a decline reason, or
/// `"unavailable"` without a reason) are unrepresentable:
///
/// - [`Self::Lowered`]: `availability = "available"`, `decline = null`, `lane = "jir"`
/// - [`Self::Semantic`]: `availability = "semantic"`, `decline = null`, `lane = "baseline"`
/// - [`Self::Fallback`]: `availability = "semantic"`, `decline = Some(reason)`, `lane = "fallback"`
/// - [`Self::Unavailable`]: `availability = "unavailable"`, `decline = Some(reason)`, `lane = "baseline"`
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LaneOutcome {
    /// The JIR lane lowered the item and produced its printed JavaScript.
    Lowered,
    /// The item has a decoded semantic body, but the lane driver did not run or did not offer it
    /// to the lowerer, so baseline JavaScript shipped instead.
    Semantic,
    /// The item has a semantic body and was offered to the lowerer, which declined and fell back
    /// to baseline JavaScript.
    Fallback(Decline),
    /// The lane has no JIR body for this item, and baseline JavaScript shipped.
    Unavailable(Decline),
}

impl LaneOutcome {
    /// How much of the item the JIR lane owns.
    pub const fn availability(&self) -> LaneAvailability {
        match self {
            Self::Lowered => LaneAvailability::Available,
            Self::Semantic | Self::Fallback(_) => LaneAvailability::Semantic,
            Self::Unavailable(_) => LaneAvailability::Unavailable,
        }
    }

    /// Which lowering printed the item.
    pub const fn lane(&self) -> ItemLane {
        match self {
            Self::Lowered => ItemLane::Jir,
            Self::Semantic | Self::Unavailable(_) => ItemLane::Baseline,
            Self::Fallback(_) => ItemLane::Fallback,
        }
    }

    /// Why the lane does not own the item, or `None` when it is [`Self::Lowered`] or unoffered
    /// [`Self::Semantic`].
    pub const fn decline(&self) -> Option<&Decline> {
        match self {
            Self::Lowered | Self::Semantic => None,
            Self::Fallback(decline) | Self::Unavailable(decline) => Some(decline),
        }
    }
}

/// One item's row.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LaneItem {
    /// The item's JavaScript identifier: [`rcgjs_object::jir::summary::SemanticKey::link_name`].
    pub name: String,
    /// The bytes the program spends on the item.
    pub bytes: u64,
    /// Ownership, decline reason (if any), and printing lane for this item.
    pub outcome: LaneOutcome,
    pub class: ItemClass,
}

impl LaneItem {
    /// The row for an item the link step has not decided anything further about: what the object's
    /// summary index already says.
    ///
    /// A summary that carries a body is [`LaneOutcome::Semantic`] rather than
    /// [`LaneOutcome::Lowered`]: having a body is not having produced JavaScript from it. A lane
    /// that lowered the item overwrites `outcome`.
    pub fn of(summary: &ItemSummary) -> LaneItem {
        let outcome = match &summary.payload {
            SummaryPayload::Available { .. } => LaneOutcome::Semantic,
            SummaryPayload::Unavailable { decline } => LaneOutcome::Unavailable(decline.clone()),
        };
        LaneItem {
            name: summary.key.link_name.as_str().to_owned(),
            bytes: u64::from(summary.estimated_bytes),
            outcome,
            class: summary.class(),
        }
    }
}

/// Writes the report to `path`, creating the parent directory if it does not exist.
pub fn write(path: impl AsRef<Path>, items: &[LaneItem]) -> io::Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, render(items))
}

/// The report's bytes: items sorted by name, then by everything else, so that two items sharing a
/// name (which the dedup rule should have prevented) still order deterministically.
pub fn render(items: &[LaneItem]) -> String {
    let mut sorted: Vec<&LaneItem> = items.iter().collect();
    sorted.sort_by(|a, b| {
        a.name
            .cmp(&b.name)
            .then_with(|| a.bytes.cmp(&b.bytes))
            .then_with(|| {
                a.outcome
                    .availability()
                    .as_str()
                    .cmp(b.outcome.availability().as_str())
            })
            .then_with(|| {
                a.outcome
                    .decline()
                    .map(Decline::code)
                    .cmp(&b.outcome.decline().map(Decline::code))
            })
            .then_with(|| a.class.0.cmp(&b.class.0))
            .then_with(|| a.outcome.lane().as_str().cmp(b.outcome.lane().as_str()))
    });

    let mut out = String::with_capacity(64 * sorted.len() + 32);
    let _ = write!(out, "{{\"schema\":{LANE_REPORT_SCHEMA},\"items\":[");
    for (index, item) in sorted.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        push_string(&mut out, &item.name);
        let _ = write!(out, ",\"bytes\":{}", item.bytes);
        out.push_str(",\"availability\":");
        push_string(&mut out, item.outcome.availability().as_str());
        out.push_str(",\"decline\":");
        match item.outcome.decline() {
            Some(decline) => push_string(&mut out, decline.code()),
            None => out.push_str("null"),
        }
        out.push_str(",\"class\":[");
        for (position, name) in item.class.names().iter().enumerate() {
            if position > 0 {
                out.push(',');
            }
            push_string(&mut out, name);
        }
        out.push_str("],\"lane\":");
        push_string(&mut out, item.outcome.lane().as_str());
        out.push('}');
    }
    out.push_str("]}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rcgjs_object::jir::decline::{EncodeDecline, LowerDecline, MergeDecline, OpClass};

    fn item(name: &str, bytes: u64, outcome: LaneOutcome) -> LaneItem {
        LaneItem {
            name: name.to_owned(),
            bytes,
            outcome,
            class: ItemClass::empty(),
        }
    }

    #[test]
    fn renders_the_shape_jir_coverage_reads() {
        let mut fallback = item(
            "b_item",
            20,
            LaneOutcome::Fallback(Decline::Lower(LowerDecline::Other {
                op: OpClass::Other,
                detail: "test".to_owned(),
            })),
        );
        fallback.class = ItemClass::REFS.union(ItemClass::UNWIND);
        let unavailable = item(
            "d_item",
            40,
            LaneOutcome::Unavailable(Decline::Encode(EncodeDecline::Disabled)),
        );
        let available = item("a_item", 10, LaneOutcome::Lowered);
        let items = vec![
            unavailable,
            fallback,
            available,
            item("c_item", 30, LaneOutcome::Semantic),
        ];
        let rendered = render(&items);
        assert_eq!(
            rendered,
            "{\"schema\":1,\"items\":[\
             {\"name\":\"a_item\",\"bytes\":10,\"availability\":\"available\",\"decline\":null,\"class\":[],\"lane\":\"jir\"},\
             {\"name\":\"b_item\",\"bytes\":20,\"availability\":\"semantic\",\"decline\":\"lower.other\",\"class\":[\"refs\",\"unwind\"],\"lane\":\"fallback\"},\
             {\"name\":\"c_item\",\"bytes\":30,\"availability\":\"semantic\",\"decline\":null,\"class\":[],\"lane\":\"baseline\"},\
             {\"name\":\"d_item\",\"bytes\":40,\"availability\":\"unavailable\",\"decline\":\"encode.disabled\",\"class\":[],\"lane\":\"baseline\"}\
             ]}\n"
        );
    }

    #[test]
    fn is_deterministic_under_input_order() {
        let first = item(
            "z",
            1,
            LaneOutcome::Unavailable(Decline::Merge(MergeDecline::BodyChoice {
                chosen: 1,
                rejected: 2,
            })),
        );
        let second = item("a", 2, LaneOutcome::Lowered);
        let third = item("m", 3, LaneOutcome::Semantic);
        let forward = render(&[first.clone(), second.clone(), third.clone()]);
        let backward = render(&[third, second, first]);
        assert_eq!(forward, backward);
    }

    #[test]
    fn escapes_a_name_that_is_not_json_safe() {
        let name = "a\"b\\c\nd\u{1}e";
        let rendered = render(&[item(name, 0, LaneOutcome::Lowered)]);
        assert!(
            rendered.contains("\"name\":\"a\\\"b\\\\c\\nd\\u0001e\""),
            "{rendered}"
        );
    }

    #[test]
    fn push_string_matches_serde_json_for_control_and_unicode_chars() {
        let mut sample = String::new();
        for code in 0u32..0x20 {
            sample.push(char::from_u32(code).expect("valid scalar"));
        }
        sample.push_str("\"\\hello caf\u{e9} \u{2260} \u{1f600}");
        let mut out = String::new();
        push_string(&mut out, &sample);
        assert_eq!(out, serde_json::to_string(&sample).expect("json string"));
    }

    #[test]
    fn writes_the_file_and_creates_its_directory() {
        let base = std::env::temp_dir().join(format!(
            "rcgjs-lane-report-{}-{}",
            std::process::id(),
            LANE_REPORT_SCHEMA
        ));
        let path = base.join("nested").join("lane.json");
        let _ = fs::remove_dir_all(&base);
        write(&path, &[item("only", 7, LaneOutcome::Lowered)]).expect("write");
        let text = fs::read_to_string(&path).expect("read");
        assert!(
            text.starts_with("{\"schema\":1,\"items\":[{\"name\":\"only\""),
            "{text}"
        );
        let _ = fs::remove_dir_all(&base);
    }
}
