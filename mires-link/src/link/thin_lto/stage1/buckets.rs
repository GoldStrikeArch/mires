//! Reachable item dense indexing and edit-stable CGU/sub-partition bucketing.

use std::collections::BTreeMap;

use mires_object::item::SynthesizedItem;
use mires_object::jir::hash::{Hash128, Hasher128};

use crate::fast_hash::LookupMap;
use crate::item::{ItemKind, JsName, LinkItem};
use crate::link::partition::{
    backing_object, stable_item_bucket, CguPartitionMap, PartitionId,
    RELEASE_FAST_PARTITION_BUCKETS,
};
use crate::opts::{Opts, Profile};

use super::keys::hash_str;
use super::MAX_PARTITION_ITEMS;

/// Profile-driven Stage 1 partitioning strategy.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Stage1BucketStrategy {
    /// `Profile::ReleaseFast` (`PartitionOnly`): fixed 32 edit-stable item-name hash buckets per
    /// crate (`0..32`, bit 31 clear), completely independent of rustc CGU boundaries and total
    /// item count so adding items never shifts existing items across buckets.
    StableItemName { num_buckets: u32 },
    /// `Profile::ReleaseSpeed` / `Profile::ReleaseSize` (and non-`ReleaseFast` optimized builds):
    /// coalesce all CGUs of a crate into one crate-level partition (`bucket = 0`), sub-splitting
    /// by module prefix only when a crate exceeds [`MAX_PARTITION_ITEMS`].
    CrateCoalesced,
}

impl Stage1BucketStrategy {
    #[inline]
    pub(super) fn for_opts(opts: &Opts) -> Self {
        match opts.profile() {
            Some(Profile::ReleaseFast) => Self::StableItemName {
                num_buckets: RELEASE_FAST_PARTITION_BUCKETS,
            },
            Some(Profile::ReleaseSpeed | Profile::ReleaseSize | Profile::Dev) | None => {
                Self::CrateCoalesced
            }
        }
    }
}

/// Computes the zero-allocation initial `(crate_name, bucket)` key for `item` under `strategy`.
#[inline]
fn stage1_partition_key_for(item: &LinkItem, strategy: Stage1BucketStrategy) -> (&str, u32) {
    let bucket = match strategy {
        Stage1BucketStrategy::StableItemName { num_buckets } => {
            stable_item_bucket(&item.crate_name, item.name.as_str(), num_buckets)
        }
        Stage1BucketStrategy::CrateCoalesced => 0,
    };
    (item.crate_name.as_str(), bucket)
}

/// Computes the initial (pre-sub-split) Stage 1 [`PartitionId`] for `item` under `opts`.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "used by Stage 1 partition bucketing unit tests")
)]
pub(super) fn stage1_partition_id_for(item: &LinkItem, opts: &Opts) -> PartitionId {
    let (crate_name, bucket) = stage1_partition_key_for(item, Stage1BucketStrategy::for_opts(opts));
    PartitionId {
        crate_name: crate_name.to_owned(),
        bucket,
    }
}

// -------------------------------------------------------------------------------------------
// Dense indexing & fast lookup-only string index (never iterated)
// -------------------------------------------------------------------------------------------

/// Deterministic fixed-key build hasher alias for Stage 1 string lookup tables.
pub(crate) use crate::fast_hash::FastBuildHasher as FastStrBuildHasher;

/// Lookup-only deterministic string hash map (never iterated, so hash layout cannot affect output).
pub(crate) type FastStrMap<'a, V> = LookupMap<&'a str, V>;

pub(super) type ReachEntries<'a> = Vec<(&'a JsName, &'a LinkItem)>;

pub(super) fn build_sorted_reachable_names(
    table: &BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
) -> (Vec<JsName>, bool) {
    let n_threads = crate::par::num_threads();
    let (mut names, missing) = if reachable.len() >= 1024 && n_threads > 1 {
        let n_chunks = (n_threads * 4).clamp(1, reachable.len());
        let chunk_size = reachable.len().div_ceil(n_chunks).max(1);
        let chunks: Vec<&[JsName]> = reachable.chunks(chunk_size).collect();
        let resolved: Vec<(Vec<JsName>, bool)> = crate::par::map(&chunks, |chunk| {
            let mut local = Vec::with_capacity(chunk.len());
            let mut m = false;
            for name in *chunk {
                if table.contains_key(name) {
                    local.push(name.clone());
                } else {
                    m = true;
                }
            }
            (local, m)
        });
        let total: usize = resolved.iter().map(|(v, _)| v.len()).sum();
        let mut flat = Vec::with_capacity(total);
        let mut missing = false;
        for (mut local, m) in resolved {
            missing |= m;
            flat.append(&mut local);
        }
        (flat, missing)
    } else {
        let mut names: Vec<JsName> = Vec::with_capacity(reachable.len());
        let mut missing = false;
        for name in reachable {
            if table.contains_key(name) {
                names.push(name.clone());
            } else {
                missing = true;
            }
        }
        (names, missing)
    };
    names.sort_unstable();
    names.dedup();
    assert!(
        names.len() < (u32::MAX - 1) as usize,
        "invariant: reachable item count fits in dense u32 index"
    );
    (names, missing)
}

pub(super) fn build_reach_index_from_sorted(sorted_names: &[JsName]) -> FastStrMap<'_, u32> {
    let mut reach_index = FastStrMap::with_capacity(sorted_names.len());
    for (idx, name) in sorted_names.iter().enumerate() {
        reach_index.insert(name.as_str(), idx as u32);
    }
    reach_index
}

pub(super) fn collect_entries_from_sorted<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    sorted_names: &[JsName],
) -> ReachEntries<'a> {
    let n_threads = crate::par::num_threads();
    if sorted_names.len() >= 1024 && n_threads > 1 {
        let n_chunks = (n_threads * 4).clamp(1, sorted_names.len());
        let chunk_size = sorted_names.len().div_ceil(n_chunks).max(1);
        let chunks: Vec<&[JsName]> = sorted_names.chunks(chunk_size).collect();
        let resolved: Vec<ReachEntries<'a>> = crate::par::map(&chunks, |chunk| {
            let mut local = Vec::with_capacity(chunk.len());
            for name in *chunk {
                if let Some(pair) = table.get_key_value(name) {
                    local.push(pair);
                }
            }
            local
        });
        let total: usize = resolved.iter().map(Vec::len).sum();
        let mut flat = Vec::with_capacity(total);
        for mut local in resolved {
            flat.append(&mut local);
        }
        flat
    } else {
        let mut flat = Vec::with_capacity(sorted_names.len());
        for name in sorted_names {
            if let Some(pair) = table.get_key_value(name) {
                flat.push(pair);
            }
        }
        flat
    }
}

pub(super) fn build_reachable_index<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
) -> (ReachEntries<'a>, FastStrMap<'a, u32>, bool) {
    let n_threads = crate::par::num_threads();
    let (mut entries, has_missing_table_item) = if reachable.len() >= 1024 && n_threads > 1 {
        let n_chunks = (n_threads * 4).clamp(1, reachable.len());
        let chunk_size = reachable.len().div_ceil(n_chunks).max(1);
        let chunks: Vec<&[JsName]> = reachable.chunks(chunk_size).collect();
        let resolved: Vec<(ReachEntries<'a>, bool)> = crate::par::map(&chunks, |chunk| {
            let mut local = Vec::with_capacity(chunk.len());
            let mut missing = false;
            for name in *chunk {
                match table.get_key_value(name) {
                    Some(pair) => local.push(pair),
                    None => missing = true,
                }
            }
            (local, missing)
        });
        let total: usize = resolved.iter().map(|(v, _)| v.len()).sum();
        let mut flat = Vec::with_capacity(total);
        let mut missing = false;
        for (mut local, m) in resolved {
            missing |= m;
            flat.append(&mut local);
        }
        (flat, missing)
    } else {
        let mut flat = Vec::with_capacity(reachable.len());
        let mut missing = false;
        for name in reachable {
            match table.get_key_value(name) {
                Some(pair) => flat.push(pair),
                None => missing = true,
            }
        }
        (flat, missing)
    };

    entries.sort_unstable_by_key(|&(name, _)| name);
    entries.dedup_by(|a, b| a.0 == b.0);
    assert!(
        entries.len() < (u32::MAX - 1) as usize,
        "invariant: reachable item count fits in dense u32 index"
    );

    let mut reach_index = FastStrMap::with_capacity(entries.len());
    for (idx, &(name, _)) in entries.iter().enumerate() {
        reach_index.insert(name.as_str(), idx as u32);
    }
    (entries, reach_index, has_missing_table_item)
}

/// Extracts up to the first two `::`-separated path segments of `debug_path`, stripping generic
/// `<...>` brackets. For `<Self as Trait>::method` impl paths, extracts the `Self` prefix before
/// `" as "` so trait impls distribute across their owning modules instead of collapsing together.
pub(super) fn module_prefix_of(debug_path: &str) -> String {
    let source = if let Some(rest) = debug_path.strip_prefix('<') {
        if let Some(as_pos) = rest.find(" as ") {
            &rest[..as_pos]
        } else {
            rest
        }
    } else {
        debug_path
    };

    let bytes = source.as_bytes();
    let mut stripped = String::with_capacity(source.len().min(64));
    let mut depth = 0u32;
    for (i, ch) in source.char_indices() {
        match ch {
            '<' => depth += 1,
            '>' if i == 0 || bytes[i - 1] != b'-' => {
                depth = depth.saturating_sub(1);
            }
            _ if depth == 0 => stripped.push(ch),
            _ => {}
        }
    }

    let mut out = String::new();
    let mut segs = 0usize;
    for seg in stripped.split("::") {
        let trimmed = seg.trim();
        if trimmed.is_empty() {
            continue;
        }
        if segs > 0 {
            out.push_str("::");
        }
        out.push_str(trimmed);
        segs += 1;
        if segs == 2 {
            break;
        }
    }
    if out.is_empty() {
        stripped
    } else {
        out
    }
}

/// Allocates a collision-free sub-partition ID with bit 30 set and bit 31 clear
/// (`0x4000_0000..=0x7fff_ffff`), strictly disjoint from both fallback buckets (`0..64`) and
/// CGU buckets (`0x8000_0000..`).
pub(super) fn alloc_sub_partition_id(
    existing: &BTreeMap<PartitionId, Vec<u32>>,
    crate_name: &str,
    orig_bucket: u32,
    tag_kind: u8,
    slot: u32,
    fine_slot: u32,
) -> PartitionId {
    let mut salt = 0u32;
    loop {
        let mut hasher = Hasher128::new();
        hasher.write(b"mires.thin_lto.sub_part.v1\0");
        hasher.write(&orig_bucket.to_le_bytes());
        hasher.write(&[tag_kind]);
        hasher.write(&slot.to_le_bytes());
        hasher.write(&fine_slot.to_le_bytes());
        if salt > 0 {
            hasher.write(&salt.to_le_bytes());
        }
        let digest = hasher.finish();
        let bucket = 0x4000_0000u32 | ((digest.lo as u32) & 0x3fff_ffff);
        let candidate = PartitionId {
            crate_name: crate_name.to_owned(),
            bucket,
        };
        if !existing.contains_key(&candidate) {
            return candidate;
        }
        salt = salt.wrapping_add(1);
    }
}

/// Returns `true` when `item` is an ESM import targeting the React / ReactDOM runtime
/// (`"react"`, `"react/*"`, `"react-dom"`, `"react-dom/*"`).
///
/// Prefers structured `SynthesizedItem::ExternImport { module, .. }` metadata when present,
/// falling back to `debug_path` only when `synthesized` is `None`.
///
/// Used by Stage 1 to keep `Profile::ReleaseFast` in `PartitionOnly` for non-React programs while
/// admitting React programs to bounded `WholeProgram` B1 so `opt::react_memo` maintains full
/// memoization parity across all release profiles.
#[inline]
pub(super) fn is_react_import_item(item: &LinkItem) -> bool {
    if item.kind != ItemKind::Import {
        return false;
    }
    let module = match item.synthesized.as_ref() {
        Some(SynthesizedItem::ExternImport { module, .. }) => module.as_str(),
        Some(_) => return false,
        None => item.debug_path.as_str(),
    };
    matches!(module, "react" | "react-dom")
        || module.starts_with("react/")
        || module.starts_with("react-dom/")
}

#[cfg(test)]
pub(super) fn partition_dense_entries(
    entries: &[(&JsName, &LinkItem)],
    opts: &Opts,
    cgu_map: &CguPartitionMap,
) -> (Vec<PartitionId>, Vec<Vec<u32>>, Vec<u32>) {
    partition_dense_entries_with_limit(entries, opts, cgu_map, super::MAX_FULL_STRPROV_ITEMS)
}

pub(super) fn partition_dense_entries_with_limit(
    entries: &[(&JsName, &LinkItem)],
    opts: &Opts,
    cgu_map: &CguPartitionMap,
    max_full_strprov_items: usize,
) -> (Vec<PartitionId>, Vec<Vec<u32>>, Vec<u32>) {
    // Only collapse `ReleaseFast` `StableItemName` buckets into `CrateCoalesced` for React apps
    // when the program is within `max_full_strprov_items` (otherwise `b1_eligible` is `false`
    // and whole-program B1 cannot engage anyway).
    let strategy = match Stage1BucketStrategy::for_opts(opts) {
        Stage1BucketStrategy::StableItemName { .. }
            if entries.len() <= max_full_strprov_items
                && entries.iter().any(|&(_, item)| is_react_import_item(item)) =>
        {
            Stage1BucketStrategy::CrateCoalesced
        }
        other => other,
    };
    let n = entries.len();
    let n_threads = crate::par::num_threads();
    let grouped_borrowed: BTreeMap<(&str, u32), Vec<u32>> = if n >= 1024 && n_threads > 1 {
        let n_chunks = (n_threads * 4).clamp(1, n);
        let chunk_size = n.div_ceil(n_chunks).max(1);
        let ranges: Vec<std::ops::Range<usize>> = (0..n)
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(n))
            .collect();
        let locals: Vec<BTreeMap<(&str, u32), Vec<u32>>> = crate::par::map(&ranges, |range| {
            let mut local: BTreeMap<(&str, u32), Vec<u32>> = BTreeMap::new();
            for (offset, &(_, item)) in entries[range.clone()].iter().enumerate() {
                let key = stage1_partition_key_for(item, strategy);
                local
                    .entry(key)
                    .or_default()
                    .push((range.start + offset) as u32);
            }
            local
        });
        let mut combined: BTreeMap<(&str, u32), Vec<u32>> = BTreeMap::new();
        for local in locals {
            for (key, mut idxs) in local {
                match combined.entry(key) {
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        slot.insert(idxs);
                    }
                    std::collections::btree_map::Entry::Occupied(mut slot) => {
                        slot.get_mut().append(&mut idxs);
                    }
                }
            }
        }
        combined
    } else {
        let mut combined: BTreeMap<(&str, u32), Vec<u32>> = BTreeMap::new();
        for (idx, &(_, item)) in entries.iter().enumerate() {
            let key = stage1_partition_key_for(item, strategy);
            combined.entry(key).or_default().push(idx as u32);
        }
        combined
    };
    let grouped: BTreeMap<PartitionId, Vec<u32>> = grouped_borrowed
        .into_iter()
        .map(|((crate_name, bucket), idxs)| {
            (
                PartitionId {
                    crate_name: crate_name.to_owned(),
                    bucket,
                },
                idxs,
            )
        })
        .collect();

    // When a standalone single-crate program (only one crate contributes object-backed items,
    // ignoring synthesized partitions such as `"generated"` ESM shim imports) is explicitly
    // compiled with multiple CGUs (`-Ccodegen-units >= 2`), preserve its CGU partitions so
    // multi-partition ThinLTO stays engaged instead of collapsing to a single partition.
    let single_object_crate =
        if matches!(strategy, Stage1BucketStrategy::CrateCoalesced) && !cgu_map.is_empty() {
            let mut object_crates = grouped.iter().filter(|(_, idxs)| {
                idxs.iter()
                    .any(|&idx| backing_object(&entries[idx as usize].1.jir).is_some())
            });
            match (object_crates.next(), object_crates.next()) {
                (Some((only_pid, _)), None) => Some(only_pid.clone()),
                _ => None,
            }
        } else {
            None
        };
    let grouped: BTreeMap<PartitionId, Vec<u32>> = if let Some(only_pid) = single_object_crate {
        let mut by_cgu: BTreeMap<PartitionId, Vec<u32>> = BTreeMap::new();
        let mut distinct_cgu_buckets = 0usize;
        if let Some(idxs) = grouped.get(&only_pid) {
            for &idx in idxs {
                let item = entries[idx as usize].1;
                let cgu_bucket =
                    backing_object(&item.jir).and_then(|obj| cgu_map.bucket_for_object(obj));
                let bucket = cgu_bucket.unwrap_or(only_pid.bucket);
                let entry = by_cgu.entry(PartitionId {
                    crate_name: only_pid.crate_name.clone(),
                    bucket,
                });
                if matches!(entry, std::collections::btree_map::Entry::Vacant(_))
                    && cgu_bucket.is_some_and(|b| (b & 0x8000_0000) != 0)
                {
                    distinct_cgu_buckets += 1;
                }
                entry.or_default().push(idx);
            }
        }
        if distinct_cgu_buckets >= 2 {
            let mut merged = by_cgu;
            for (pid, idxs) in grouped {
                if pid != only_pid {
                    merged.insert(pid, idxs);
                }
            }
            merged
        } else {
            grouped
        }
    } else {
        grouped
    };

    // Under `CrateCoalesced` (`release-speed` / `release-size`), deterministically sub-split
    // oversized crate partitions (> MAX_PARTITION_ITEMS) by module prefix (and by item name hash
    // if any module bucket still exceeds 2x the cap) so giant crates scale cleanly across cores.
    // Under `StableItemName` (`release-fast`), keep fixed item-name buckets independent of total
    // item count so adding items never shifts existing items across buckets.
    let any_oversized = matches!(strategy, Stage1BucketStrategy::CrateCoalesced)
        && grouped
            .values()
            .any(|idxs| idxs.len() > MAX_PARTITION_ITEMS);
    let final_grouped: BTreeMap<PartitionId, Vec<u32>> = if any_oversized {
        let mut split_map: BTreeMap<PartitionId, Vec<u32>> = BTreeMap::new();
        for (pid, idxs) in grouped {
            if idxs.len() <= MAX_PARTITION_ITEMS {
                split_map.insert(pid, idxs);
                continue;
            }
            let num_sub = idxs.len().div_ceil(MAX_PARTITION_ITEMS).clamp(2, 64);
            let mut sub_buckets: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
            for idx in idxs {
                let prefix = module_prefix_of(&entries[idx as usize].1.debug_path);
                let mut hasher = Hasher128::new();
                hasher.write(b"mires.thin_lto.sub_mod.v1\0");
                hasher.write(&pid.bucket.to_le_bytes());
                hash_str(&mut hasher, &prefix);
                let slot = (hasher.finish().lo % (num_sub as u64)) as u32;
                sub_buckets.entry(slot).or_default().push(idx);
            }
            for (slot, sub_idxs) in sub_buckets {
                if sub_idxs.len() > MAX_PARTITION_ITEMS * 2 {
                    let k = sub_idxs.len().div_ceil(MAX_PARTITION_ITEMS).clamp(2, 64);
                    let mut fine_buckets: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
                    for idx in sub_idxs {
                        let name = entries[idx as usize].0;
                        let fine_slot =
                            (Hash128::of(name.as_str().as_bytes()).lo % (k as u64)) as u32;
                        fine_buckets.entry(fine_slot).or_default().push(idx);
                    }
                    for (fine_slot, fine_idxs) in fine_buckets {
                        let sub_pid = alloc_sub_partition_id(
                            &split_map,
                            &pid.crate_name,
                            pid.bucket,
                            1,
                            slot,
                            fine_slot,
                        );
                        split_map.insert(sub_pid, fine_idxs);
                    }
                } else {
                    let sub_pid =
                        alloc_sub_partition_id(&split_map, &pid.crate_name, pid.bucket, 0, slot, 0);
                    split_map.insert(sub_pid, sub_idxs);
                }
            }
        }
        split_map
    } else {
        grouped
    };

    let mut part_ids = Vec::with_capacity(final_grouped.len());
    let mut part_items = Vec::with_capacity(final_grouped.len());
    let mut item_part = vec![0u32; n];
    for (pid, idxs) in final_grouped {
        let part_idx = part_ids.len() as u32;
        for &item_idx in &idxs {
            item_part[item_idx as usize] = part_idx;
        }
        part_ids.push(pid);
        part_items.push(idxs);
    }
    (part_ids, part_items, item_part)
}
