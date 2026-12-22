//! Cross-crate duplicate item merging and conflict autopsy.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

use crate::diag::Sink;
use crate::item::{ItemSummary, JsName, LinkItem, CLEANUP_LOWERING_REQUIRED};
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
    dedup_with_source_ranks(dcx, items, &[], Some(conflicts))
}

struct CollisionInfo {
    orig_idx: usize,
    name: JsName,
    existing_path: String,
    item_path: String,
}

struct ShardOutput {
    /// Surviving names sorted descending so `.pop()` yields strictly ascending order.
    names_desc: Vec<JsName>,
    /// Surviving items in lockstep with `names_desc`.
    items_desc: Vec<LinkItem>,
    collisions: Vec<CollisionInfo>,
    conflicts: Vec<(usize, ConflictRecord)>,
}

fn shard_for_name(name: &str, mask: usize) -> usize {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in name.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    ((hash ^ (hash >> 32)) as usize) & mask
}

fn dedup_shard(shard: Vec<(usize, LinkItem, u32)>, collect_conflicts: bool) -> ShardOutput {
    let mut slots: Vec<(Option<LinkItem>, u32)> = Vec::with_capacity(shard.len());
    let mut index_by_name: HashMap<JsName, usize> = HashMap::with_capacity(shard.len());
    let mut collisions: Vec<CollisionInfo> = Vec::new();
    let mut conflicts: Vec<(usize, ConflictRecord)> = Vec::new();

    for (orig_idx, item, item_rank) in shard {
        let Some(&slot_idx) = index_by_name.get(&item.name) else {
            let slot_idx = slots.len();
            index_by_name.insert(item.name.clone(), slot_idx);
            slots.push((Some(item), item_rank));
            continue;
        };
        let (existing_opt, existing_rank) = &mut slots[slot_idx];
        let existing = existing_opt
            .as_mut()
            .expect("invariant: dedup slot populated before merge");
        match (existing.jir.summary(), item.jir.summary()) {
            (Some(left), Some(right)) => {
                if existing.synthesized.is_some()
                    && item.synthesized.is_some()
                    && existing.synthesized != item.synthesized
                {
                    collisions.push(CollisionInfo {
                        orig_idx,
                        name: item.name,
                        existing_path: existing.debug_path.clone(),
                        item_path: item.debug_path,
                    });
                    continue;
                }
                let decision = crate::jir::summary::merge_duplicates(left, right);
                apply_duplicate(
                    existing,
                    existing_rank,
                    IncomingDuplicate {
                        orig_idx,
                        item,
                        rank: item_rank,
                    },
                    decision,
                    DuplicateApplyCx {
                        collisions: &mut collisions,
                        conflicts: collect_conflicts.then_some(&mut conflicts),
                    },
                );
            }
            // No summary on one side (for example, a link-synthesized item): fall back to printed
            // text comparison.
            _ if existing.code() == item.code() => merge_metadata_fast(existing, &item),
            _ => collisions.push(CollisionInfo {
                orig_idx,
                name: item.name,
                existing_path: existing.debug_path.clone(),
                item_path: item.debug_path,
            }),
        }
    }

    let mut ordered: Vec<(JsName, usize)> = index_by_name.into_iter().collect();
    ordered.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut names_desc = Vec::with_capacity(ordered.len());
    let mut items_desc = Vec::with_capacity(ordered.len());
    for (name, slot_idx) in ordered {
        let item = slots[slot_idx]
            .0
            .take()
            .expect("invariant: each dedup slot index is unique");
        names_desc.push(name);
        items_desc.push(item);
    }
    ShardOutput {
        names_desc,
        items_desc,
        collisions,
        conflicts,
    }
}

/// Deduplicates items like [`dedup`], preferring immutable `.rlib` backing objects (rank `> 0`)
/// over volatile leaf `.o` objects (rank `0`) and preferring the defining crate (then more
/// upstream `.rlib`s, higher rank in Cargo/rustc's reverse-topological link order) when two copies
/// normalize to equal bodies (`MergeDecision::Merge`). Keeping the most edit-stable upstream
/// `Arc<Object>` prevents edits to downstream crates from changing `SectionId::Interns`/`Origins`
/// checksums of shared generic monomorphizations and invalidating unrelated cached partitions.
pub(super) fn dedup_with_source_ranks(
    dcx: &Sink,
    items: Vec<LinkItem>,
    source_ranks: &[u32],
    conflicts: Option<&mut Vec<ConflictRecord>>,
) -> BTreeMap<JsName, LinkItem> {
    let workers = crate::par::num_threads();
    let collect_conflicts = conflicts.is_some();

    let shard_outputs = if items.len() <= 2048 || workers <= 1 {
        let single: Vec<(usize, LinkItem, u32)> = items
            .into_iter()
            .enumerate()
            .map(|(idx, item)| {
                let rank = source_ranks.get(idx).copied().unwrap_or(0);
                (idx, item, rank)
            })
            .collect();
        vec![dedup_shard(single, collect_conflicts)]
    } else {
        // Partition items by deterministic name hash while preserving exact input order within
        // each shard so every occurrence of a symbol lands in the same shard and duplicate merges,
        // losing-item drops, and sorting all run in parallel across worker threads.
        let shard_count = (workers * 2).next_power_of_two().clamp(4, 32);
        let mask = shard_count - 1;
        let per_shard_cap = items.len() / shard_count + 64;
        let mut shards: Vec<Vec<(usize, LinkItem, u32)>> = (0..shard_count)
            .map(|_| Vec::with_capacity(per_shard_cap))
            .collect();
        for (idx, item) in items.into_iter().enumerate() {
            let rank = source_ranks.get(idx).copied().unwrap_or(0);
            let shard_idx = shard_for_name(item.name.as_str(), mask);
            shards[shard_idx].push((idx, item, rank));
        }
        crate::par::map_owned(shards, |shard| dedup_shard(shard, collect_conflicts))
    };

    let mut all_collisions: Vec<CollisionInfo> = Vec::new();
    let mut all_conflicts: Vec<(usize, ConflictRecord)> = Vec::new();
    let mut shard_names: Vec<Vec<JsName>> = Vec::with_capacity(shard_outputs.len());
    let mut shard_items: Vec<Vec<LinkItem>> = Vec::with_capacity(shard_outputs.len());
    for output in shard_outputs {
        all_collisions.extend(output.collisions);
        all_conflicts.extend(output.conflicts);
        if !output.names_desc.is_empty() {
            shard_names.push(output.names_desc);
            shard_items.push(output.items_desc);
        }
    }

    if !all_collisions.is_empty() {
        all_collisions.sort_by_key(|info| info.orig_idx);
        for info in all_collisions {
            report_collision(dcx, &info.name, &info.existing_path, &info.item_path);
        }
    }
    if let Some(out_conflicts) = conflicts {
        if !all_conflicts.is_empty() {
            all_conflicts.sort_by_key(|(orig_idx, _)| *orig_idx);
            out_conflicts.extend(all_conflicts.into_iter().map(|(_, rec)| rec));
        }
    }

    if shard_names.len() == 1 {
        let names = shard_names.pop().expect("invariant: one non-empty shard");
        let items = shard_items.pop().expect("invariant: one non-empty shard");
        return names
            .into_iter()
            .rev()
            .zip(items.into_iter().rev())
            .collect();
    }

    let mut heap: BinaryHeap<Reverse<(JsName, usize)>> =
        BinaryHeap::with_capacity(shard_names.len());
    for (shard_idx, names) in shard_names.iter_mut().enumerate() {
        if let Some(name) = names.pop() {
            heap.push(Reverse((name, shard_idx)));
        }
    }
    let mut table = BTreeMap::new();
    while let Some(Reverse((name, shard_idx))) = heap.pop() {
        let item = shard_items[shard_idx]
            .pop()
            .expect("invariant: shard items stay in lockstep with shard names");
        if let Some(next_name) = shard_names[shard_idx].pop() {
            heap.push(Reverse((next_name, shard_idx)));
        }
        table.insert(name, item);
    }
    table
}

fn is_defining_crate(item: &LinkItem) -> bool {
    if item.crate_name.is_empty() {
        return false;
    }
    let path = item.debug_path.as_str();
    let trimmed = path.strip_prefix('<').unwrap_or(path);
    if trimmed
        .strip_prefix(item.crate_name.as_str())
        .is_some_and(|rest| rest.starts_with("::") || rest.is_empty())
    {
        return true;
    }
    item.name
        .as_str()
        .strip_prefix(item.crate_name.as_str())
        .is_some_and(|rest| rest.starts_with('$'))
}

fn should_prefer_incoming_backing(
    existing: &LinkItem,
    existing_rank: u32,
    incoming: &LinkItem,
    incoming_rank: u32,
) -> bool {
    if existing.zombies.len() != incoming.zombies.len()
        || existing.map.segments.is_empty() != incoming.map.segments.is_empty()
        || (existing.jir.has_body() && !incoming.jir.has_body())
    {
        return false;
    }
    if existing_rank == 0 && incoming_rank > 0 {
        return true;
    }
    if existing_rank > 0 && incoming_rank > 0 {
        let existing_def = is_defining_crate(existing);
        let incoming_def = is_defining_crate(incoming);
        if incoming_def && !existing_def {
            return true;
        }
        if existing_def && !incoming_def {
            return false;
        }
        return incoming_rank > existing_rank;
    }
    false
}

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

/// Avoids cloning & replacing identical `PhysicalSummary`/`ThinSummary` values on every duplicate
/// merge while preserving exact equality-intersection semantics.
fn merge_summaries_fast(target: &mut LinkItem, other: &LinkItem) {
    let target_phys = target.jir.summary().and_then(ItemSummary::physical);
    if target_phys.is_some() && target_phys != other.jir.summary().and_then(ItemSummary::physical) {
        target.merge_physical_summary(other);
    }
    let target_thin = target.jir.summary().and_then(ItemSummary::thin);
    if target_thin.is_some() && target_thin != other.jir.summary().and_then(ItemSummary::thin) {
        target.merge_thin_summary(other);
    }
}

fn merge_metadata_fast(target: &mut LinkItem, other: &LinkItem) {
    let opt_empty = other.optimization.selections.is_empty()
        && other.optimization.applied.is_empty()
        && target.optimization.selections.is_empty()
        && target.optimization.applied.is_empty();
    let merged_alloc = target.allocator_provider.merge(other.allocator_provider);
    if opt_empty
        && merged_alloc == target.allocator_provider
        && (target.jir.has_body() || !other.jir.has_body())
    {
        return;
    }
    target.merge_duplicate_metadata(other);
}

struct IncomingDuplicate {
    orig_idx: usize,
    item: LinkItem,
    rank: u32,
}

struct DuplicateApplyCx<'a> {
    collisions: &'a mut Vec<CollisionInfo>,
    conflicts: Option<&'a mut Vec<(usize, ConflictRecord)>>,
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
    existing: &mut LinkItem,
    existing_rank: &mut u32,
    incoming: IncomingDuplicate,
    decision: MergeDecision,
    cx: DuplicateApplyCx<'_>,
) {
    let IncomingDuplicate {
        orig_idx,
        item,
        rank: item_rank,
    } = incoming;
    let DuplicateApplyCx {
        collisions,
        conflicts,
    } = cx;
    if !matches!(decision, MergeDecision::Error(_)) {
        let owes = |item: &LinkItem| declined_cleanup(item) || cleanup_body(item);
        if declined_cleanup(&item) && !owes(existing) {
            adopt_body(existing, item);
            *existing_rank = item_rank;
            return;
        }
        if declined_cleanup(existing) && !owes(&item) {
            return;
        }
    }
    match decision {
        MergeDecision::Merge => {
            if should_prefer_incoming_backing(existing, *existing_rank, &item, item_rank) {
                let mut winner = item;
                merge_summaries_fast(&mut winner, existing);
                merge_metadata_fast(&mut winner, existing);
                let winner_crate = std::mem::take(&mut winner.crate_name);
                adopt_body(existing, winner);
                existing.crate_name = winner_crate;
                *existing_rank = item_rank;
            } else {
                merge_summaries_fast(existing, &item);
                merge_metadata_fast(existing, &item);
            }
        }
        MergeDecision::Available(Side::Left) => {
            merge_metadata_fast(existing, &item);
        }
        MergeDecision::Available(Side::Right) => {
            merge_metadata_fast(existing, &item);
            adopt_body(existing, item);
            *existing_rank = item_rank;
        }
        MergeDecision::Choose { keep, .. } => {
            if let Some(conflicts) = conflicts {
                conflicts.push((orig_idx, duplicate_conflict(existing, &item)));
            }
            merge_metadata_fast(existing, &item);
            if keep == Side::Right {
                adopt_body(existing, item);
                *existing_rank = item_rank;
            }
        }
        MergeDecision::Error(_) => collisions.push(CollisionInfo {
            orig_idx,
            name: item.name,
            existing_path: existing.debug_path.clone(),
            item_path: item.debug_path,
        }),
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
fn report_collision(dcx: &Sink, name: &JsName, existing_path: &str, item_path: &str) {
    let mut diag = dcx.struct_err(format!(
        "mires: two different definitions of `{name}` (`{existing_path}` and `{item_path}`) \
         reached the same program",
    ));
    // By far the likeliest cause, and one whose message is otherwise baffling: the two crates that
    // codegenned this instantiation printed it under different backend options. Every option that
    // changes an item's *text* — `js-minify`, `js-structure`, `js-queue` — has to be the same for
    // the whole program, the sysroot's `core` included.
    diag.note(
        "every object in a program must be compiled with the same `-Cllvm-args=js-*` \
         options; rebuild the sysroot with the ones this crate uses \
         (`cargo mires sysroot --clean`)",
    );
    diag.emit();
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use crate::item::{ItemKind, ItemMap, ItemSummary, LinkJir, Linkage};
    use crate::jir::hash::Hash128;
    use crate::jir::semantic::{DefinitionId, ItemId};

    use super::*;

    fn mk_merge_item(
        name: &str,
        crate_name: &str,
        debug_path: &str,
        js: &str,
        hash: u64,
    ) -> LinkItem {
        let js_name = JsName::new(name.to_owned());
        let h = Hash128 { lo: hash, hi: 0 };
        let id = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 42,
            },
            instantiation: 42,
        };
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(id)).with_hashes(h, h);
        LinkItem {
            name: js_name,
            kind: ItemKind::Fn,
            js: js.to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: debug_path.to_owned(),
            crate_name: crate_name.to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: LinkJir::from_summary(summary),
        }
    }

    #[test]
    fn is_defining_crate_recognizes_local_debug_paths_without_crate_prefix() {
        let local_copy = mk_merge_item("foo$bar$baz$h01", "foo", "bar::baz", "/*foo*/", 7);
        let foreign_copy = mk_merge_item("foo$bar$baz$h01", "app", "foo::bar::baz", "/*app*/", 7);
        let prefix_clash =
            mk_merge_item("foo_extra$bar$h01", "foo", "foo_extra::bar", "/*clash*/", 7);
        let angle_copy = mk_merge_item(
            "core$fmt$h01",
            "core",
            "<core::fmt::Formatter>::write_str",
            "/*core*/",
            7,
        );

        assert!(is_defining_crate(&local_copy));
        assert!(!is_defining_crate(&foreign_copy));
        assert!(!is_defining_crate(&prefix_clash));
        assert!(is_defining_crate(&angle_copy));
    }

    #[test]
    fn dedup_prefers_rlib_over_leaf_defining_crate_over_non_defining_and_upstream_rlib() {
        let dcx = Sink::new();

        // 1. Defining crate `.rlib` wins over downstream `.rlib` even when `debug_path` omits the
        //    crate prefix (crate-local rustc debug_path).
        let downstream = mk_merge_item(
            "mid$util$helper$h01",
            "app_lib",
            "mid::util::helper",
            "/*downstream*/",
            11,
        );
        let defining = mk_merge_item(
            "mid$util$helper$h01",
            "mid",
            "util::helper",
            "/*defining*/",
            11,
        );
        let leaf = mk_merge_item(
            "mid$util$helper$h01",
            "leaf_bin",
            "mid::util::helper",
            "/*leaf*/",
            11,
        );
        let table =
            dedup_with_source_ranks(&dcx, vec![leaf, downstream, defining], &[0, 1, 2], None);
        assert_eq!(dcx.errors(), 0);
        let kept = &table[&JsName::new("mid$util$helper$h01".to_owned())];
        assert_eq!(kept.crate_name, "mid");
        assert_eq!(kept.js, "/*defining*/");

        // Defining crate stays pinned even if a higher-rank non-defining upstream `.rlib` appears later.
        let defining_low = mk_merge_item(
            "mid$util$helper$h02",
            "mid",
            "util::helper",
            "/*defining*/",
            12,
        );
        let non_defining_high = mk_merge_item(
            "mid$util$helper$h02",
            "other_upstream",
            "mid::util::helper",
            "/*other*/",
            12,
        );
        let table2 =
            dedup_with_source_ranks(&dcx, vec![defining_low, non_defining_high], &[1, 5], None);
        assert_eq!(dcx.errors(), 0);
        assert_eq!(
            table2[&JsName::new("mid$util$helper$h02".to_owned())].crate_name,
            "mid"
        );

        // 2. When neither `.rlib` is the defining crate (e.g. a generic monomorphization from
        //    `core` emitted in two intermediate crates), the more upstream `.rlib` (higher rank)
        //    wins, while same-rank ties keep the first-seen copy deterministically.
        let mono_down = mk_merge_item(
            "core$iter$map$h03",
            "app_ui",
            "core::iter::map",
            "/*app_ui*/",
            13,
        );
        let mono_up_first = mk_merge_item(
            "core$iter$map$h03",
            "shared_dep",
            "core::iter::map",
            "/*shared_dep_cgu0*/",
            13,
        );
        let mono_up_second = mk_merge_item(
            "core$iter$map$h03",
            "shared_dep",
            "core::iter::map",
            "/*shared_dep_cgu1*/",
            13,
        );
        let table3 = dedup_with_source_ranks(
            &dcx,
            vec![mono_down, mono_up_first, mono_up_second],
            &[1, 3, 3],
            None,
        );
        assert_eq!(dcx.errors(), 0);
        let kept3 = &table3[&JsName::new("core$iter$map$h03".to_owned())];
        assert_eq!(kept3.crate_name, "shared_dep");
        assert_eq!(kept3.js, "/*shared_dep_cgu0*/");
    }

    #[test]
    fn parallel_sharded_dedup_matches_single_shard_deterministically() {
        // Exceeds the 2048-item parallel threshold with mixed duplicates, defining-crate winners,
        // upstream `.rlib` rank winners, and deterministic collision reporting.
        let mut items = Vec::with_capacity(3000);
        let mut ranks = Vec::with_capacity(3000);
        for i in 0..1200u64 {
            let name = format!("dep$mod$fn_{i:04}$h{i:016x}");
            items.push(mk_merge_item(
                &name,
                "leaf",
                &format!("dep::mod::fn_{i:04}"),
                "/*leaf*/",
                i + 1,
            ));
            ranks.push(0);
            items.push(mk_merge_item(
                &name,
                "mid",
                &format!("dep::mod::fn_{i:04}"),
                "/*mid*/",
                i + 1,
            ));
            ranks.push(1);
            items.push(mk_merge_item(
                &name,
                "dep",
                &format!("mod::fn_{i:04}"),
                "/*dep*/",
                i + 1,
            ));
            ranks.push(2);
        }
        // Add 2 distinct non-JIR collisions to verify deterministic diagnostic ordering.
        for idx in 0..2 {
            let name = format!("clash_{idx}");
            let mut a = mk_merge_item(&name, "a", "a::clash", "function clash(){return 1;}\n", 9);
            a.jir = LinkJir::Synthesized;
            let mut b = mk_merge_item(&name, "b", "b::clash", "function clash(){return 2;}\n", 9);
            b.jir = LinkJir::Synthesized;
            items.push(a);
            ranks.push(0);
            items.push(b);
            ranks.push(1);
        }

        let single_input: Vec<(usize, LinkItem, u32)> = items
            .clone()
            .into_iter()
            .enumerate()
            .map(|(idx, it)| (idx, it, ranks[idx]))
            .collect();
        let single = dedup_shard(single_input, false);
        let expected: BTreeMap<JsName, LinkItem> = single
            .names_desc
            .into_iter()
            .rev()
            .zip(single.items_desc.into_iter().rev())
            .collect();

        let dcx = Sink::new();
        let parallel = dedup_with_source_ranks(&dcx, items, &ranks, None);
        assert_eq!(dcx.errors(), single.collisions.len() as u32);
        assert_eq!(parallel.len(), expected.len());
        for ((k_p, v_p), (k_e, v_e)) in parallel.iter().zip(expected.iter()) {
            assert_eq!(k_p, k_e);
            assert_eq!(v_p.crate_name, v_e.crate_name);
            assert_eq!(v_p.js, v_e.js);
        }
        let sample = &parallel[&JsName::new("dep$mod$fn_0042$h000000000000002a".to_owned())];
        assert_eq!(sample.crate_name, "dep");
        assert_eq!(sample.js, "/*dep*/");
    }
}
