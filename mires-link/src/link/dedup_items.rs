//! Cross-crate duplicate item merging and conflict autopsy.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};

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
    /// Winning source stability rank in lockstep with `names_desc`.
    ranks_desc: Vec<u32>,
    collisions: Vec<CollisionInfo>,
    conflicts: Vec<(usize, ConflictRecord)>,
}

fn merge_pair(
    existing: &mut LinkItem,
    existing_rank: &mut u32,
    incoming: IncomingDuplicate,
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
                return;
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
                    collisions,
                    conflicts,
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
        merge_pair(
            existing,
            existing_rank,
            IncomingDuplicate {
                orig_idx,
                item,
                rank: item_rank,
            },
            DuplicateApplyCx {
                collisions: &mut collisions,
                conflicts: collect_conflicts.then_some(&mut conflicts),
            },
        );
    }

    let mut ordered: Vec<(JsName, usize)> = index_by_name.into_iter().collect();
    ordered.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut names_desc = Vec::with_capacity(ordered.len());
    let mut items_desc = Vec::with_capacity(ordered.len());
    let mut ranks_desc = Vec::with_capacity(ordered.len());
    for (name, slot_idx) in ordered {
        let rank = slots[slot_idx].1;
        let item = slots[slot_idx]
            .0
            .take()
            .expect("invariant: each dedup slot index is unique");
        names_desc.push(name);
        items_desc.push(item);
        ranks_desc.push(rank);
    }
    ShardOutput {
        names_desc,
        items_desc,
        ranks_desc,
        collisions,
        conflicts,
    }
}

struct ShardedDedupStreams {
    names: Vec<Vec<JsName>>,
    items: Vec<Vec<LinkItem>>,
    ranks: Vec<Vec<u32>>,
}

fn run_sharded_dedup(
    dcx: &Sink,
    items: Vec<LinkItem>,
    source_ranks: &[u32],
    conflicts: Option<&mut Vec<ConflictRecord>>,
) -> ShardedDedupStreams {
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
    let mut shard_ranks: Vec<Vec<u32>> = Vec::with_capacity(shard_outputs.len());
    for output in shard_outputs {
        all_collisions.extend(output.collisions);
        all_conflicts.extend(output.conflicts);
        if !output.names_desc.is_empty() {
            shard_names.push(output.names_desc);
            shard_items.push(output.items_desc);
            shard_ranks.push(output.ranks_desc);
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
    ShardedDedupStreams {
        names: shard_names,
        items: shard_items,
        ranks: shard_ranks,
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
    let ShardedDedupStreams {
        names: mut shard_names,
        items: mut shard_items,
        ..
    } = run_sharded_dedup(dcx, items, source_ranks, conflicts);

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

/// Deduplicates `.rlib` items into a deterministically sorted `Vec<(JsName, LinkItem, u32)>`
/// retaining each winner's source stability rank so a cached `.rlib` base can be merged with leaf
/// `.o` items in O(leaf + unique_rlib) without re-deduping every `.rlib` archive member.
pub(super) fn dedup_with_source_ranks_returning_ranks(
    dcx: &Sink,
    items: Vec<LinkItem>,
    source_ranks: &[u32],
) -> Vec<(JsName, LinkItem, u32)> {
    let ShardedDedupStreams {
        names: mut shard_names,
        items: mut shard_items,
        ranks: mut shard_ranks,
    } = run_sharded_dedup(dcx, items, source_ranks, None);
    let total: usize = shard_names.iter().map(Vec::len).sum();
    if shard_names.is_empty() {
        return Vec::new();
    }
    if shard_names.len() == 1 {
        let names = shard_names.pop().expect("invariant: one non-empty shard");
        let items = shard_items.pop().expect("invariant: one non-empty shard");
        let ranks = shard_ranks.pop().expect("invariant: one non-empty shard");
        return names
            .into_iter()
            .rev()
            .zip(items.into_iter().rev())
            .zip(ranks.into_iter().rev())
            .map(|((n, it), r)| (n, it, r))
            .collect();
    }

    let mut heap: BinaryHeap<Reverse<(JsName, usize)>> =
        BinaryHeap::with_capacity(shard_names.len());
    for (shard_idx, names) in shard_names.iter_mut().enumerate() {
        if let Some(name) = names.pop() {
            heap.push(Reverse((name, shard_idx)));
        }
    }
    let mut out = Vec::with_capacity(total);
    while let Some(Reverse((name, shard_idx))) = heap.pop() {
        let item = shard_items[shard_idx]
            .pop()
            .expect("invariant: shard items stay in lockstep with shard names");
        let rank = shard_ranks[shard_idx]
            .pop()
            .expect("invariant: shard ranks stay in lockstep with shard names");
        if let Some(next_name) = shard_names[shard_idx].pop() {
            heap.push(Reverse((next_name, shard_idx)));
        }
        out.push((name, item, rank));
    }
    out
}

/// Merges fresh leaf `.o` items (rank 0) with a pre-deduped, sorted `.rlib` base (ranks >= 1) and
/// an optional trailing `shim_import` (rank 0), preserving exact [`dedup_with_source_ranks`]
/// tie-breaking, linkage, cleanup, metadata, and collision semantics.
pub(super) fn merge_leaf_with_rlib_base(
    dcx: &Sink,
    leaf_items: Vec<LinkItem>,
    rlib_base: &[(JsName, LinkItem, u32)],
    shim: Option<LinkItem>,
) -> BTreeMap<JsName, LinkItem> {
    let leaf_deduped = dedup_with_source_ranks_returning_ranks(dcx, leaf_items, &[]);
    let leaf_names: HashSet<&str> = leaf_deduped.iter().map(|(n, _, _)| n.as_str()).collect();

    let mut rlib_overlap: HashMap<&str, usize> = HashMap::new();
    let mut rlib_only_indices: Vec<usize> = Vec::with_capacity(rlib_base.len());
    for (idx, (name, _, _)) in rlib_base.iter().enumerate() {
        if leaf_names.contains(name.as_str()) {
            rlib_overlap.insert(name.as_str(), idx);
        } else {
            rlib_only_indices.push(idx);
        }
    }

    let workers = crate::par::num_threads();
    let rlib_only_cloned: Vec<(JsName, LinkItem)> = if rlib_only_indices.len() > 2048 && workers > 1
    {
        let chunk_size = rlib_only_indices.len().div_ceil(workers * 4).max(256);
        let chunks: Vec<&[usize]> = rlib_only_indices.chunks(chunk_size).collect();
        crate::par::map(&chunks, |chunk| {
            let mut out = Vec::with_capacity(chunk.len());
            for &idx in *chunk {
                let (name, item, _) = &rlib_base[idx];
                out.push((name.clone(), item.clone()));
            }
            out
        })
        .into_iter()
        .flatten()
        .collect()
    } else {
        rlib_only_indices
            .iter()
            .map(|&idx| {
                let (name, item, _) = &rlib_base[idx];
                (name.clone(), item.clone())
            })
            .collect()
    };

    let mut collisions: Vec<CollisionInfo> = Vec::new();
    let mut merged_leaf: Vec<(JsName, LinkItem)> = Vec::with_capacity(leaf_deduped.len());
    for (name, mut leaf_item, mut rank) in leaf_deduped {
        if let Some(&rlib_idx) = rlib_overlap.get(name.as_str()) {
            let (_, rlib_item, rlib_rank) = &rlib_base[rlib_idx];
            merge_pair(
                &mut leaf_item,
                &mut rank,
                IncomingDuplicate {
                    orig_idx: rlib_idx,
                    item: rlib_item.clone(),
                    rank: *rlib_rank,
                },
                DuplicateApplyCx {
                    collisions: &mut collisions,
                    conflicts: None,
                },
            );
        }
        merged_leaf.push((name, leaf_item));
    }
    if !collisions.is_empty() {
        collisions.sort_by_key(|info| info.orig_idx);
        for info in collisions {
            report_collision(dcx, &info.name, &info.existing_path, &info.item_path);
        }
    }

    // Both `merged_leaf` and `rlib_only_cloned` are strictly sorted and disjoint.
    let mut table = BTreeMap::new();
    let mut leaf_iter = merged_leaf.into_iter().peekable();
    let mut rlib_iter = rlib_only_cloned.into_iter().peekable();
    loop {
        match (leaf_iter.peek(), rlib_iter.peek()) {
            (Some((ln, _)), Some((rn, _))) => {
                if ln <= rn {
                    let (k, v) = leaf_iter.next().expect("peeked");
                    table.insert(k, v);
                } else {
                    let (k, v) = rlib_iter.next().expect("peeked");
                    table.insert(k, v);
                }
            }
            (Some(_), None) => {
                table.extend(leaf_iter);
                break;
            }
            (None, Some(_)) => {
                table.extend(rlib_iter);
                break;
            }
            (None, None) => break,
        }
    }

    if let Some(shim_item) = shim {
        match table.entry(shim_item.name.clone()) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(shim_item);
            }
            std::collections::btree_map::Entry::Occupied(mut slot) => {
                let mut existing_rank = 0u32;
                let mut shim_collisions = Vec::new();
                merge_pair(
                    slot.get_mut(),
                    &mut existing_rank,
                    IncomingDuplicate {
                        orig_idx: usize::MAX,
                        item: shim_item,
                        rank: 0,
                    },
                    DuplicateApplyCx {
                        collisions: &mut shim_collisions,
                        conflicts: None,
                    },
                );
                for info in shim_collisions {
                    report_collision(dcx, &info.name, &info.existing_path, &info.item_path);
                }
            }
        }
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
                merge_metadata_fast(existing, &winner);
                adopt_body(existing, winner);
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

/// Replaces the item's body, printed text, and emitting-crate provenance (`crate_name`,
/// `debug_path`) with the winning duplicate's.
///
/// An item's JavaScript, JIR body, and crate provenance move together whenever a duplicate wins
/// (`Merge`, `Available(Right)`, `Choose { keep: Right }`, or `declined_cleanup`) so duplicate
/// merging stays strictly associative between `dedup_with_source_ranks` and
/// `merge_leaf_with_rlib_base`. What does **not** move is everything the *link step* decided about
/// the name — linkage above all. Objects are read before rlibs and an rlib's items are demoted as
/// they are read, so adopting a whole `LinkItem` from an rlib would quietly un-root the program's
/// entry point.
fn adopt_body(existing: &mut LinkItem, winner: LinkItem) {
    existing.js = winner.js;
    existing.refs = winner.refs;
    existing.map = winner.map;
    existing.zombies = winner.zombies;
    existing.synthesized = winner.synthesized;
    existing.jir = winner.jir;
    existing.crate_name = winner.crate_name;
    existing.debug_path = winner.debug_path;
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

    #[test]
    fn merge_leaf_with_rlib_base_matches_full_dedup_with_source_ranks() {
        let mut leaf_exported = mk_merge_item(
            "dep$mod$entry$h01",
            "leaf",
            "dep::mod::entry",
            "/*leaf*/",
            101,
        );
        leaf_exported.linkage = Linkage::exported(JsName::new("dep$mod$entry$h01".to_owned()));
        let leaf_only = mk_merge_item("leaf$only$h02", "leaf", "leaf::only", "/*leaf-only*/", 102);

        let rlib_mid = mk_merge_item(
            "dep$mod$entry$h01",
            "mid",
            "dep::mod::entry",
            "/*mid*/",
            101,
        );
        let rlib_def = mk_merge_item("dep$mod$entry$h01", "dep", "mod::entry", "/*dep*/", 101);
        let rlib_only_mid = mk_merge_item(
            "core$helper$h03",
            "mid",
            "core::helper",
            "/*mid-core*/",
            103,
        );
        let rlib_only_up = mk_merge_item("core$helper$h03", "core", "helper", "/*core*/", 103);
        let mut shim = mk_merge_item(
            "__rt",
            "generated",
            "./shim.js",
            "import * as __rt from \"./shim.js\";\n",
            1,
        );
        shim.kind = ItemKind::Import;
        shim.jir = LinkJir::Synthesized;

        // Reference: full `dedup_with_source_ranks`.
        let dcx_ref = Sink::new();
        let full = dedup_with_source_ranks(
            &dcx_ref,
            vec![
                leaf_exported.clone(),
                leaf_only.clone(),
                rlib_mid.clone(),
                rlib_only_mid.clone(),
                rlib_def.clone(),
                rlib_only_up.clone(),
                shim.clone(),
            ],
            &[0, 0, 1, 1, 2, 2, 0],
            None,
        );
        assert_eq!(dcx_ref.errors(), 0);

        // Cached rlib base + merge_leaf_with_rlib_base.
        let dcx_base = Sink::new();
        let rlib_base = dedup_with_source_ranks_returning_ranks(
            &dcx_base,
            vec![rlib_mid, rlib_only_mid, rlib_def, rlib_only_up],
            &[1, 1, 2, 2],
        );
        assert_eq!(dcx_base.errors(), 0);
        let merged = merge_leaf_with_rlib_base(
            &dcx_base,
            vec![leaf_exported, leaf_only],
            &rlib_base,
            Some(shim),
        );
        assert_eq!(dcx_base.errors(), 0);

        assert_eq!(merged.len(), full.len());
        for ((km, vm), (kf, vf)) in merged.iter().zip(full.iter()) {
            assert_eq!(km, kf);
            assert_eq!(vm.crate_name, vf.crate_name);
            assert_eq!(vm.js, vf.js);
            assert_eq!(vm.linkage, vf.linkage);
        }
        // Exported linkage on leaf survived while adopting defining-crate rlib backing!
        let entry = &merged[&JsName::new("dep$mod$entry$h01".to_owned())];
        assert!(entry.linkage.is_exported());
        assert_eq!(entry.crate_name, "dep");
        assert_eq!(entry.js, "/*dep*/");
    }

    fn mk_declined_item(
        name: &str,
        crate_name: &str,
        debug_path: &str,
        cleanup_zombie: bool,
    ) -> LinkItem {
        let js_name = JsName::new(name.to_owned());
        let id = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 42,
            },
            instantiation: 42,
        };
        let summary = ItemSummary::synthetic_unavailable(
            js_name.clone(),
            Some(id),
            crate::jir::decline::EncodeDecline::ThreadLocal,
        );
        let zombies = if cleanup_zombie {
            vec![crate::item::Zombie {
                loc: "src/lib.rs:1:1".to_owned(),
                message: format!("{CLEANUP_LOWERING_REQUIRED} (encoding: None)"),
            }]
        } else {
            Vec::new()
        };
        LinkItem {
            name: js_name,
            kind: ItemKind::Fn,
            js: format!("/*declined:{crate_name}*/"),
            refs: BTreeSet::new(),
            zombies,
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

    fn mk_unwind_merge_item(
        name: &str,
        crate_name: &str,
        debug_path: &str,
        js: &str,
        hash: u64,
    ) -> LinkItem {
        let mut item = mk_merge_item(name, crate_name, debug_path, js, hash);
        if let Some(summary) = item.jir.summary_mut() {
            if let crate::jir::summary::SummaryPayload::Available { class, .. } =
                &mut summary.payload
            {
                class.insert(crate::jir::summary::ItemClass::UNWIND);
            }
        }
        item
    }

    #[test]
    fn crate_name_is_strictly_associative_between_full_dedup_and_rlib_base_merge() {
        let assert_parity = |label: &str,
                             leaf: LinkItem,
                             rlib1: LinkItem,
                             rlib2: LinkItem,
                             expected_crate: &str| {
            let name = leaf.name.clone();
            let dcx_full = Sink::new();
            let full = dedup_with_source_ranks(
                &dcx_full,
                vec![leaf.clone(), rlib1.clone(), rlib2.clone()],
                &[0, 1, 2],
                None,
            );
            assert_eq!(dcx_full.errors(), 0, "{label}: full dedup errors");

            let dcx_base = Sink::new();
            let rlib_base =
                dedup_with_source_ranks_returning_ranks(&dcx_base, vec![rlib1, rlib2], &[1, 2]);
            assert_eq!(dcx_base.errors(), 0, "{label}: rlib_base errors");
            let merged = merge_leaf_with_rlib_base(&dcx_base, vec![leaf], &rlib_base, None);
            assert_eq!(dcx_base.errors(), 0, "{label}: merge_leaf errors");

            let f = &full[&name];
            let m = &merged[&name];
            assert_eq!(m.crate_name, f.crate_name, "{label}: crate_name diverged");
            assert_eq!(
                m.crate_name, expected_crate,
                "{label}: unexpected winner crate"
            );
            assert_eq!(m.debug_path, f.debug_path, "{label}: debug_path diverged");
            assert_eq!(m.js, f.js, "{label}: js diverged");
            assert_eq!(m.linkage, f.linkage, "{label}: linkage diverged");
            assert_eq!(m.zombies, f.zombies, "{label}: zombies diverged");
        };

        // 1. Exact live-reproduced 3-way `(leaf[B1, "app"], rlib1[B2, "dep"], rlib2[B2, "alloc"])`
        //    where `Choose(Right)` picks B2 over B1 and `Merge` prefers defining crate `alloc`.
        let mut leaf_exported = mk_merge_item(
            "alloc$vec$grow$h01",
            "app",
            "alloc::vec::grow",
            "/*leaf-B1*/",
            200,
        );
        leaf_exported.linkage = Linkage::exported(JsName::new("alloc$vec$grow$h01".to_owned()));
        assert_parity(
            "choose-right-then-merge-defining",
            leaf_exported,
            mk_merge_item(
                "alloc$vec$grow$h01",
                "dep",
                "alloc::vec::grow",
                "/*dep-B2*/",
                100,
            ),
            mk_merge_item(
                "alloc$vec$grow$h01",
                "alloc",
                "vec::grow",
                "/*alloc-B2*/",
                100,
            ),
            "alloc",
        );

        // 2. `Choose(Left)` on `(leaf[B1], rlib1[B2])` followed by `Merge` with `rlib2[B1]`:
        //    `rlib1 * rlib2` hits `Choose(Right)` -> must adopt `alloc` so `leaf * (rlib1 * rlib2)`
        //    matches `(leaf * rlib1) * rlib2`.
        assert_parity(
            "choose-left-then-rlib-choose-right",
            mk_merge_item(
                "alloc$str$join$h02",
                "app",
                "alloc::str::join",
                "/*app-B1*/",
                100,
            ),
            mk_merge_item(
                "alloc$str$join$h02",
                "dep",
                "alloc::str::join",
                "/*dep-B2*/",
                200,
            ),
            mk_merge_item(
                "alloc$str$join$h02",
                "alloc",
                "str::join",
                "/*alloc-B1*/",
                100,
            ),
            "alloc",
        );

        // 3. `Choose(Right)` where `rlib1` is already the defining crate (`alloc`, rank 1) and
        //    `rlib2` is a higher-rank non-defining crate (`dep`, rank 2).
        assert_parity(
            "choose-right-defining-rlib1-beats-rlib2",
            mk_merge_item(
                "alloc$box$new$h03",
                "app",
                "alloc::box::new",
                "/*app-B1*/",
                200,
            ),
            mk_merge_item(
                "alloc$box$new$h03",
                "alloc",
                "box::new",
                "/*alloc-B2*/",
                100,
            ),
            mk_merge_item(
                "alloc$box$new$h03",
                "dep",
                "alloc::box::new",
                "/*dep-B2*/",
                100,
            ),
            "alloc",
        );

        // 4. `Available(Right)` when leaf has no body and rlibs share body B2.
        assert_parity(
            "available-right-then-merge",
            mk_declined_item("alloc$rc$clone$h04", "app", "alloc::rc::clone", false),
            mk_merge_item(
                "alloc$rc$clone$h04",
                "dep",
                "alloc::rc::clone",
                "/*dep-B2*/",
                100,
            ),
            mk_merge_item(
                "alloc$rc$clone$h04",
                "alloc",
                "rc::clone",
                "/*alloc-B2*/",
                100,
            ),
            "alloc",
        );

        // 5. `declined_cleanup` beating a cleanup-free leaf body across two rlibs.
        assert_parity(
            "declined-cleanup-over-cleanup-free-leaf",
            mk_merge_item(
                "alloc$sync$drop$h05",
                "app",
                "alloc::sync::drop",
                "/*app-nocleanup*/",
                50,
            ),
            mk_declined_item("alloc$sync$drop$h05", "dep", "alloc::sync::drop", true),
            mk_declined_item("alloc$sync$drop$h05", "alloc", "sync::drop", true),
            "alloc",
        );

        // 6. `declined_cleanup` on rlib1 superseded by an unwind-capable body on rlib2.
        assert_parity(
            "declined-cleanup-superseded-by-unwind-body",
            mk_merge_item(
                "alloc$vec$drain$h06",
                "app",
                "alloc::vec::drain",
                "/*app-nocleanup*/",
                50,
            ),
            mk_declined_item("alloc$vec$drain$h06", "dep", "alloc::vec::drain", true),
            mk_unwind_merge_item(
                "alloc$vec$drain$h06",
                "alloc",
                "vec::drain",
                "/*alloc-unwind*/",
                90,
            ),
            "alloc",
        );
    }
}
