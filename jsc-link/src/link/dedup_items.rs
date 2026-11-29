//! Cross-crate duplicate item merging and conflict autopsy.

use std::collections::BTreeMap;

use crate::diag::Sink;
use crate::item::{JsName, LinkItem, CLEANUP_LOWERING_REQUIRED};
use crate::jir::conflict::{self, ConflictRecord, ConflictRelation};
use crate::jir::summary::{MergeDecision, Side};

/// One entry per name, under W4's identity rule.
///
/// v1 compared the two items' **printed text** and raised a hard error whenever it differed. That
/// asked the wrong question twice over: two objects compiled with different emit options differ in
/// every item's text (which [`super::Read::extend`] now catches once, against the header, with a
/// message that names the fix), and two crates that ran one item through different MIR pipelines
/// print bodies that mean the same thing.
///
/// So the identity is `SemanticKey` and the comparison is the normalized body hash:
///
/// * different Rust items under one JavaScript name — still a hard error, and now the only one;
/// * equal normalized bodies — merge, keeping either;
/// * a body on one side only — keep the side that has one;
/// * different normalized bodies — keep the one with cleanup edges when only one has them, else
///   the smaller hash, and record the choice for the autopsy.
///
/// Format 19 objects and link-synthesized items carry no summary; those fall back to v1's text
/// comparison, which is all there is to go on. That path disappears with format 19.
pub(super) fn dedup(
    dcx: &Sink,
    items: Vec<LinkItem>,
    conflicts: &mut Vec<ConflictRecord>,
) -> BTreeMap<JsName, LinkItem> {
    let mut table: BTreeMap<JsName, LinkItem> = BTreeMap::new();
    for item in items {
        let Some(existing) = table.get_mut(&item.name) else {
            table.insert(item.name.clone(), item);
            continue;
        };
        match (existing.jir.summary.as_ref(), item.jir.summary.as_ref()) {
            (Some(left), Some(right)) => {
                let decision = crate::jir::summary::merge_duplicates(left, right);
                apply_duplicate(dcx, existing, item, decision, conflicts);
            }
            // No summary on one side: a format 19 object, or an item this link step made up.
            // v1's comparison is the only evidence there is.
            _ if existing.code() == item.code() => existing.merge_duplicate_metadata(&item),
            _ => report_collision(dcx, existing, &item),
        }
    }
    table
}

/// Whether a copy's producer recorded that it owes cleanup it could not lower: it has no JIR body,
/// and its baseline text carries the [`CLEANUP_LOWERING_REQUIRED`] zombie instead.
fn declined_cleanup(item: &LinkItem) -> bool {
    !item.jir.has_body()
        && item
            .zombies
            .iter()
            .any(|zombie| zombie.message.starts_with(CLEANUP_LOWERING_REQUIRED))
}

/// Whether a copy's JIR body has cleanup edges, by its summary.
fn cleanup_body(item: &LinkItem) -> bool {
    item.jir.summary.as_ref().is_some_and(|summary| {
        summary
            .class
            .contains(crate::jir::summary::ItemClass::UNWIND)
    })
}

/// Acts on one [`MergeDecision`], folding the loser's metadata into the winner either way.
///
/// A cleanup obligation survives deduplication. Between two bodies,
/// [`crate::jir::summary::merge_duplicates`] already keeps the one with cleanup edges. A copy that
/// owes cleanup but declined encoding ([`declined_cleanup`]) is kept, zombie and all, over a copy
/// whose body has no cleanup edges: the two were lowered from one Rust body, so the second came
/// from MIR that had lost its cleanup paths. If that copy is reachable its zombie fails the link,
/// which is the fail-closed outcome; nothing of the losing body is folded in, because
/// [`LinkItem::merge_duplicate_metadata`] would hand it the cleanup-free body.
fn apply_duplicate(
    dcx: &Sink,
    existing: &mut LinkItem,
    item: LinkItem,
    decision: MergeDecision,
    conflicts: &mut Vec<ConflictRecord>,
) {
    if !matches!(decision, MergeDecision::Error(_)) {
        let owes = |item: &LinkItem| declined_cleanup(item) || cleanup_body(item);
        if declined_cleanup(&item) && !owes(existing) {
            adopt_body(existing, item);
            return;
        }
        if declined_cleanup(existing) && !owes(&item) {
            return;
        }
    }
    match decision {
        MergeDecision::Merge => {
            existing.merge_physical_summary(&item);
            existing.merge_duplicate_metadata(&item);
        }
        MergeDecision::Available(Side::Left) => {
            existing.merge_duplicate_metadata(&item);
        }
        MergeDecision::Available(Side::Right) => {
            existing.merge_duplicate_metadata(&item);
            adopt_body(existing, item);
        }
        MergeDecision::Choose { keep, .. } => {
            conflicts.push(duplicate_conflict(existing, &item));
            existing.merge_duplicate_metadata(&item);
            if keep == Side::Right {
                adopt_body(existing, item);
            }
        }
        MergeDecision::Error(_) => report_collision(dcx, existing, &item),
    }
}

/// Replaces the item's body with the duplicate's, and its printed text with it.
///
/// An item's JavaScript and its JIR body are two spellings of one thing: taking one without the
/// other would print a body the summary does not describe. What does **not** move is everything
/// the *link step* decided about the name — linkage above all. Objects are read before rlibs and
/// an rlib's items are demoted as they are read, so adopting a whole `LinkItem` from an rlib would
/// quietly un-root the program's entry point.
fn adopt_body(existing: &mut LinkItem, winner: LinkItem) {
    existing.js = winner.js;
    existing.refs = winner.refs;
    existing.map = winner.map;
    existing.zombies = winner.zombies;
    existing.jir = winner.jir;
    if existing.dts.is_none() {
        existing.dts = winner.dts;
    }
}

/// The autopsy record for two duplicates whose bodies differ. Both are decoded here — the only
/// place the link step inflates a body it has not proved reachable, and only for the pairs the
/// rule actually had to choose between.
fn duplicate_conflict(existing: &LinkItem, item: &LinkItem) -> ConflictRecord {
    let entry = |item: &LinkItem| conflict::ConflictEntry {
        origin: item.crate_name.clone(),
        path: item.debug_path.clone(),
        blob: item
            .jir
            .summary
            .as_ref()
            .and_then(|summary| summary.body_hash),
        normalized: item
            .jir
            .summary
            .as_ref()
            .and_then(|summary| summary.semantic_hash),
    };
    let entries = vec![entry(existing), entry(item)];
    let name = existing.name.as_str().to_owned();
    let normalized = |item: &LinkItem| {
        let mut jir = item.jir.clone();
        jir.decode().ok()?;
        let body = jir.body.as_ref()?;
        let interns = jir.interns()?;
        Some((
            crate::jir::summary::NormalizedBody::of(body, interns),
            jir.origins.clone(),
        ))
    };
    match (normalized(existing), normalized(item)) {
        (Some((left, left_origins)), Some((right, right_origins))) => {
            let origins = left_origins.as_ref().zip(right_origins.as_ref());
            ConflictRecord::of(&name, ConflictRelation::Duplicate, &left, &right, origins)
                .with_entries(entries)
        }
        _ => ConflictRecord::undecodable(
            name,
            ConflictRelation::Duplicate,
            "a body did not decode",
            entries,
        ),
    }
}

/// v1's "two different definitions" error, which now fires only for a real name collision.
fn report_collision(dcx: &Sink, existing: &LinkItem, item: &LinkItem) {
    let mut diag = dcx.struct_err(format!(
        "rustc_codegen_js: two different definitions of `{}` (`{}` and `{}`) \
         reached the same program",
        item.name, existing.debug_path, item.debug_path
    ));
    // By far the likeliest cause, and one whose message is otherwise baffling: the two crates that
    // codegenned this instantiation printed it under different backend options. Every option that
    // changes an item's *text* — `js-minify`, `js-structure`, `js-queue` — has to be the same for
    // the whole program, the sysroot's `core` included.
    diag.note(
        "every object in a program must be compiled with the same `-Cllvm-args=js-*` \
         options; rebuild the sysroot with the ones this crate uses \
         (`JS_EXTRA_ARGS='...' scripts/build_sysroot.sh`)",
    );
    diag.emit();
}
