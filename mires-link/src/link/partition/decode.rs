//! Targeted S3/S5 JIR body decoding for miss partitions and facade metadata.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mires_object::jir::summary::ItemClass;
use mires_object::object::ItemKind;

use crate::diag::Sink;
use crate::item::{JsName, LinkItem, LinkJir};
use crate::opts::Opts;

use super::{is_offered_item, origin_policy};

// -------------------------------------------------------------------------------------------
// Targeted decoding
// -------------------------------------------------------------------------------------------

pub(crate) fn decode_name_set(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    names: &[JsName],
    opts: &Opts,
) {
    let origin_policy = origin_policy(opts);
    let mut to_decode_names: Vec<JsName> = Vec::new();
    let mut seen: BTreeSet<JsName> = BTreeSet::new();
    for name in names {
        let Some(item) = table.get(name) else {
            continue;
        };
        let needs_decode = match &item.jir {
            LinkJir::Encoded { summary, .. } => summary.has_body(),
            LinkJir::Decoded { origins, .. } => {
                origin_policy.needs_for_jir(&item.jir) && origins.is_none()
            }
            LinkJir::EvictedFn { .. } => true,
            LinkJir::Synthesized | LinkJir::SummaryOnly { .. } => false,
        };
        if needs_decode && seen.insert(name.clone()) {
            to_decode_names.push(name.clone());
        }
    }
    if to_decode_names.is_empty() {
        return;
    }
    if crate::par::num_threads() > 1 && to_decode_names.len() > 1 {
        let to_decode: Vec<(JsName, LinkJir)> = to_decode_names
            .into_iter()
            .filter_map(|name| {
                let item = table.get_mut(&name)?;
                Some((name, std::mem::take(&mut item.jir)))
            })
            .collect();
        let decoded = crate::par::map_owned(to_decode, |(name, mut jir)| {
            let load_origins = origin_policy.needs_for_jir(&jir);
            let res = jir.decode_with_origins(load_origins);
            (name, jir, res)
        });
        for (name, jir, res) in decoded {
            if let Some(item) = table.get_mut(&name) {
                item.jir = jir;
            }
            if let Err(err) = res {
                dcx.err(format!(
                    "mires: {err}; rebuild the sysroot and dependencies \
                     (`cargo mires sysroot --clean`)"
                ));
            }
        }
    } else {
        for name in to_decode_names {
            let Some(item) = table.get_mut(&name) else {
                continue;
            };
            let load_origins = origin_policy.needs_for_jir(&item.jir);
            if let Err(err) = item.jir.decode_with_origins(load_origins) {
                dcx.err(format!(
                    "mires: {err}; rebuild the sysroot and dependencies \
                     (`cargo mires sysroot --clean`)"
                ));
            }
        }
    }
}

pub(super) fn decode_all_reachable_bodies(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &mut Vec<JsName>,
    opts: &Opts,
) {
    let mut prepared: BTreeSet<JsName> = reachable.iter().cloned().collect();
    let mut cursor = 0usize;
    while cursor < reachable.len() {
        let wave_end = reachable.len();
        let wave: Vec<JsName> = reachable[cursor..wave_end].to_vec();
        decode_name_set(dcx, table, &wave, opts);
        while cursor < wave_end {
            let name = reachable[cursor].clone();
            cursor += 1;
            let Some(item) = table.get(&name) else {
                continue;
            };
            let mut deps: Vec<JsName> = item.refs.iter().cloned().collect();
            deps.extend(crate::link::collect_jir_link_dependencies(&item.jir));
            for dep in deps {
                if table.contains_key(&dep) && prepared.insert(dep.clone()) {
                    reachable.push(dep);
                }
            }
        }
    }
}

/// Decodes ONLY the items required to lower `miss_offered` with 100% exact `ItemIndex`,
/// `VtableIndex`, `DropGlueIndex`, and `StdCrateIndex`:
/// 1. Every item in `miss_offered` (expanding `miss_offered` & `reachable` if any decoded body
///    reveals new `collect_jir_link_dependencies`).
/// 2. Direct external deps (`item.refs`) of `miss_offered`.
/// 3. All reachable `ItemKind::Vtable` items.
/// 4. When any miss item carries `ItemClass::HOST`, all reachable `drop_in_place` items.
/// 5. Minimal `core` + `Location::caller` items for `StdCrateIndex` / panic locations.
pub(super) fn decode_for_miss_batch(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &mut Vec<JsName>,
    live: &mut BTreeSet<JsName>,
    miss_offered: &mut Vec<JsName>,
    opts: &Opts,
) {
    // 1. Decode `miss_offered` to a fixpoint if any body reveals new semantic link dependencies.
    let mut cursor = 0usize;
    let mut miss_set: BTreeSet<JsName> = miss_offered.iter().cloned().collect();
    while cursor < miss_offered.len() {
        let wave_end = miss_offered.len();
        let wave: Vec<JsName> = miss_offered[cursor..wave_end].to_vec();
        decode_name_set(dcx, table, &wave, opts);
        let mut s2_queue: VecDeque<JsName> = VecDeque::new();
        for name in &wave {
            let Some(item) = table.get(name) else {
                continue;
            };
            for dep in crate::link::collect_jir_link_dependencies(&item.jir) {
                if table.contains_key(&dep) && live.insert(dep.clone()) {
                    reachable.push(dep.clone());
                    s2_queue.push_back(dep);
                }
            }
        }
        while let Some(dep) = s2_queue.pop_front() {
            if let Some(item) = table.get(&dep) {
                if is_offered_item(item, opts) && miss_set.insert(dep.clone()) {
                    miss_offered.push(dep.clone());
                }
                for next in &item.refs {
                    if table.contains_key(next) && live.insert(next.clone()) {
                        reachable.push(next.clone());
                        s2_queue.push_back(next.clone());
                    }
                }
            }
        }
        cursor = wave_end;
    }
    miss_offered.sort();
    miss_offered.dedup();

    // 2. Collect direct external deps + reachable vtables + host drop glues.
    let any_miss_host = miss_offered.iter().any(|name| {
        table.get(name).is_some_and(|item| {
            item.jir
                .summary()
                .is_some_and(|s| s.class().contains(ItemClass::HOST))
        })
    });
    let mut extra_to_decode: Vec<JsName> = Vec::new();
    for name in miss_offered.iter() {
        if let Some(item) = table.get(name) {
            for dep in &item.refs {
                if table.contains_key(dep) && !miss_set.contains(dep) {
                    extra_to_decode.push(dep.clone());
                }
            }
        }
    }
    for name in reachable.iter() {
        let Some(item) = table.get(name) else {
            continue;
        };
        if item.kind == ItemKind::Vtable
            || (any_miss_host && item.debug_path.contains("drop_in_place"))
        {
            extra_to_decode.push(name.clone());
        }
    }
    decode_name_set(dcx, table, &extra_to_decode, opts);
    ensure_core_and_location_decoded(dcx, table, reachable, opts);
}

pub(crate) fn ensure_core_and_location_decoded(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
) {
    let mut needed: Vec<JsName> = Vec::new();
    let mut saw_core = false;
    for name in reachable {
        let Some(item) = table.get(name) else {
            continue;
        };
        if !item.jir.has_body() {
            continue;
        }
        if item.crate_name == "core" && !saw_core {
            saw_core = true;
            needed.push(name.clone());
        }
        if item.debug_path.contains("Location::caller") || item.linkage.is_exported() {
            needed.push(name.clone());
        }
    }
    if !needed.is_empty() {
        decode_name_set(dcx, table, &needed, opts);
    }
}
