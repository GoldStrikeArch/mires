//! Reachable item dense indexing and edit-stable CGU/sub-partition bucketing.

use std::collections::BTreeMap;

use mires_object::jir::hash::{Hash128, Hasher128};

use crate::fast_hash::LookupMap;
use crate::item::{JsName, LinkItem};
use crate::link::partition::{partition_id_for_with_cgu, CguPartitionMap, PartitionId};

use super::keys::hash_str;
use super::MAX_PARTITION_ITEMS;

// -------------------------------------------------------------------------------------------
// Dense indexing & fast lookup-only string index (never iterated)
// -------------------------------------------------------------------------------------------

/// Deterministic fixed-key build hasher alias for Stage 1 string lookup tables.
pub(crate) use crate::fast_hash::FastBuildHasher as FastStrBuildHasher;

/// Lookup-only deterministic string hash map (never iterated, so hash layout cannot affect output).
pub(crate) type FastStrMap<'a, V> = LookupMap<&'a str, V>;

pub(super) type ReachEntries<'a> = Vec<(&'a JsName, &'a LinkItem)>;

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

pub(super) fn partition_dense_entries(
    entries: &[(&JsName, &LinkItem)],
    cgu_map: &CguPartitionMap,
) -> (Vec<PartitionId>, Vec<Vec<u32>>, Vec<u32>) {
    let n = entries.len();
    let n_threads = crate::par::num_threads();
    let grouped: BTreeMap<PartitionId, Vec<u32>> = if n >= 1024 && n_threads > 1 {
        let n_chunks = (n_threads * 4).clamp(1, n);
        let chunk_size = n.div_ceil(n_chunks).max(1);
        let ranges: Vec<std::ops::Range<usize>> = (0..n)
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(n))
            .collect();
        let locals: Vec<BTreeMap<PartitionId, Vec<u32>>> = crate::par::map(&ranges, |range| {
            let mut local: BTreeMap<PartitionId, Vec<u32>> = BTreeMap::new();
            for (offset, &(_, item)) in entries[range.clone()].iter().enumerate() {
                let pid = partition_id_for_with_cgu(item, cgu_map);
                local
                    .entry(pid)
                    .or_default()
                    .push((range.start + offset) as u32);
            }
            local
        });
        let mut combined: BTreeMap<PartitionId, Vec<u32>> = BTreeMap::new();
        for local in locals {
            for (pid, mut idxs) in local {
                match combined.entry(pid) {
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
        let mut combined: BTreeMap<PartitionId, Vec<u32>> = BTreeMap::new();
        for (idx, &(_, item)) in entries.iter().enumerate() {
            let pid = partition_id_for_with_cgu(item, cgu_map);
            combined.entry(pid).or_default().push(idx as u32);
        }
        combined
    };

    // Deterministically sub-split oversized CGU/fallback partitions (> MAX_PARTITION_ITEMS) by
    // module prefix (and by item name hash if any module bucket still exceeds 2x the cap) so
    // giant monolithic CGUs scale cleanly across all cores without altering small partitions.
    let any_oversized = grouped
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
