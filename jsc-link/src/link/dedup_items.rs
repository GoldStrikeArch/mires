//! Cross-crate duplicate item merging and conflict autopsy.

use std::collections::{BTreeMap, HashMap};

use crate::diag::Sink;
use crate::item::{JsName, LinkItem, CLEANUP_LOWERING_REQUIRED};
use crate::jir::conflict::{self, ConflictRecord, ConflictRelation};
use crate::jir::summary::{MergeDecision, Side};

/// Deduplicates items by name using `SemanticKey` identity and normalized body hashes.
///
/// Emit-option mismatches across objects are caught up front by [`super::Read::extend`] against
/// the object header, while two crates that ran the same Rust item through different MIR pipelines
/// still share a `SemanticKey`:
///
/// * different Rust items under one JavaScript name — hard collision error;
/// * equal normalized bodies — merge, keeping either;
/// * a body on one side only — keep the side that has one;
/// * different normalized bodies — keep the one with cleanup edges when only one has them, else
///   the smaller hash, and record the choice for the autopsy.
///
/// Items without a JIR summary (such as link-synthesized items) fall back to comparing printed
/// text.
#[cfg(test)]
pub(super) fn dedup(
    dcx: &Sink,
    items: Vec<LinkItem>,
    conflicts: &mut Vec<ConflictRecord>,
) -> BTreeMap<JsName, LinkItem> {
    dedup_with_rlib_start(dcx, items, usize::MAX, Some(conflicts))
}

/// Deduplicates items like [`dedup`], preferring immutable `.rlib` backing objects (indices
/// `>= rlib_start`) over volatile leaf `.o` objects when two copies normalize to equal bodies
/// (`MergeDecision::Merge`). Keeping the upstream `.rlib` `Arc<Object>` prevents edits to a leaf
/// crate from changing `SectionId::Interns`/`Origins` checksums of shared upstream generic
/// monomorphizations and invalidating unrelated cached partitions.
pub(super) fn dedup_with_rlib_start(
    dcx: &Sink,
    items: Vec<LinkItem>,
    rlib_start: usize,
    mut conflicts: Option<&mut Vec<ConflictRecord>>,
) -> BTreeMap<JsName, LinkItem> {
    let mut slots: Vec<(Option<LinkItem>, bool)> = Vec::with_capacity(items.len());
    let mut index_by_name: HashMap<JsName, usize> = HashMap::with_capacity(items.len());
    for (idx, item) in items.into_iter().enumerate() {
        let item_from_rlib = idx >= rlib_start;
        let Some(&slot_idx) = index_by_name.get(&item.name) else {
            let slot_idx = slots.len();
            index_by_name.insert(item.name.clone(), slot_idx);
            slots.push((Some(item), item_from_rlib));
            continue;
        };
        let (existing_opt, existing_from_rlib) = &mut slots[slot_idx];
        let existing = existing_opt
            .as_mut()
            .expect("invariant: dedup slot populated before merge");
        match (existing.jir.summary(), item.jir.summary()) {
            (Some(left), Some(right)) => {
                if existing.synthesized.is_some()
                    && item.synthesized.is_some()
                    && existing.synthesized != item.synthesized
                {
                    report_collision(dcx, existing, &item);
                    continue;
                }
                let decision = crate::jir::summary::merge_duplicates(left, right);
                apply_duplicate(
                    dcx,
                    existing,
                    existing_from_rlib,
                    item,
                    item_from_rlib,
                    decision,
                    conflicts.as_deref_mut(),
                );
            }
            // No summary on one side (for example, a link-synthesized item): fall back to printed
            // text comparison.
            _ if existing.code() == item.code() => existing.merge_duplicate_metadata(&item),
            _ => report_collision(dcx, existing, &item),
        }
    }
    let mut ordered: Vec<(JsName, usize)> = index_by_name.into_iter().collect();
    ordered.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    ordered
        .into_iter()
        .map(|(name, slot_idx)| {
            let item = slots[slot_idx]
                .0
                .take()
                .expect("invariant: each dedup slot index is unique");
            (name, item)
        })
        .collect()
}

fn is_defining_crate(item: &LinkItem) -> bool {
    if item.crate_name.is_empty() {
        return false;
    }
    let path = item.debug_path.as_str();
    let trimmed = path.strip_prefix('<').unwrap_or(path);
    trimmed
        .strip_prefix(item.crate_name.as_str())
        .is_some_and(|rest| rest.starts_with("::") || rest.is_empty())
}

fn should_prefer_incoming_backing(
    existing: &LinkItem,
    existing_from_rlib: bool,
    incoming: &LinkItem,
    incoming_from_rlib: bool,
) -> bool {
    if existing.zombies.len() != incoming.zombies.len()
        || existing.map.segments.is_empty() != incoming.map.segments.is_empty()
        || (existing.jir.has_body() && !incoming.jir.has_body())
    {
        return false;
    }
    if !existing_from_rlib && incoming_from_rlib {
        return true;
    }
    existing_from_rlib
        && incoming_from_rlib
        && !is_defining_crate(existing)
        && is_defining_crate(incoming)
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
    item.jir.summary().is_some_and(|summary| {
        summary
            .class()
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
    existing_from_rlib: &mut bool,
    item: LinkItem,
    item_from_rlib: bool,
    decision: MergeDecision,
    conflicts: Option<&mut Vec<ConflictRecord>>,
) {
    if !matches!(decision, MergeDecision::Error(_)) {
        let owes = |item: &LinkItem| declined_cleanup(item) || cleanup_body(item);
        if declined_cleanup(&item) && !owes(existing) {
            adopt_body(existing, item);
            *existing_from_rlib = item_from_rlib;
            return;
        }
        if declined_cleanup(existing) && !owes(&item) {
            return;
        }
    }
    match decision {
        MergeDecision::Merge => {
            if should_prefer_incoming_backing(existing, *existing_from_rlib, &item, item_from_rlib)
            {
                let mut winner = item;
                winner.merge_physical_summary(existing);
                winner.merge_thin_summary(existing);
                winner.merge_duplicate_metadata(existing);
                let winner_crate = std::mem::take(&mut winner.crate_name);
                adopt_body(existing, winner);
                existing.crate_name = winner_crate;
                *existing_from_rlib = item_from_rlib;
            } else {
                existing.merge_physical_summary(&item);
                existing.merge_thin_summary(&item);
                existing.merge_duplicate_metadata(&item);
            }
        }
        MergeDecision::Available(Side::Left) => {
            existing.merge_duplicate_metadata(&item);
        }
        MergeDecision::Available(Side::Right) => {
            existing.merge_duplicate_metadata(&item);
            adopt_body(existing, item);
            *existing_from_rlib = item_from_rlib;
        }
        MergeDecision::Choose { keep, .. } => {
            if let Some(conflicts) = conflicts {
                conflicts.push(duplicate_conflict(existing, &item));
            }
            existing.merge_duplicate_metadata(&item);
            if keep == Side::Right {
                adopt_body(existing, item);
                *existing_from_rlib = item_from_rlib;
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
    existing.synthesized = winner.synthesized;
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
        hashes: item.jir.summary().and_then(|summary| {
            conflict::BodyHashes::from_options(summary.body_hash(), summary.semantic_hash())
        }),
    };
    let entries = vec![entry(existing), entry(item)];
    let name = existing.name.as_str().to_owned();
    let normalized = |item: &LinkItem| {
        let mut jir = item.jir.clone();
        jir.decode().ok()?;
        let body = jir.body()?;
        let interns = jir.interns()?;
        Some((
            crate::jir::summary::NormalizedBody::of(body, interns),
            jir.origins().cloned(),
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

/// Reports a hard link error when two distinct definitions collide under one JavaScript name.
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
