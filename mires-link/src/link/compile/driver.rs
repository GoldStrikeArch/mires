//! Keep speculative lowering separate from installation. A rejected representation
//! changes how other items call or access it, so a retry must rebuild dependent IR
//! and refresh its analyses before committing any declarations.
//!
//! Phase order is encoded in [`super::monolithic::run_with_opts`] via the move-consumed
//! `LaneSession` typestate chain (`PhaseA` -> `PhaseB1Planned` -> `PhaseB2Ready` ->
//! `PhaseCLowered` -> `PhaseInstalled`); partitioned ThinLTO enters through
//! [`run_thin_lto_lane`] and partitioned baseline enters through
//! [`run_partitioned_baseline_lane`].

use std::collections::BTreeMap;

use crate::diag::Sink;
use crate::item::{JsName, LinkItem};
use crate::opts::Opts;

use super::baseline_adapter::run_partitioned_baseline_with_cgu;
#[cfg(test)]
pub(super) use super::monolithic::run_with_opts;
use super::monolithic::run_with_opts_and_policy;
use super::report::LaneOutput;
#[cfg(test)]
use super::report::LaneRun;
use super::thin_lto_adapter::run_thin_lto_lane_with_cgu;

#[cfg(test)]
pub(super) use super::abi_screen::{propagated_alloc_term, LocalAbiScreener, LocalLowering};
#[cfg(test)]
pub(super) use super::baseline_adapter::run_partitioned_baseline;
#[cfg(test)]
pub(super) use super::commit::{
    apply, prepare_commits, prepare_commits_sparse, CommitAction, PrepareCommitsCx,
};
#[cfg(test)]
pub(super) use super::fat_region::{
    HeapSnapshot, InstalledStrRegion, LinkWorld, NativeContainerModes, StrProvState,
};
#[cfg(test)]
pub(super) use super::indexes::{
    build_scoped_indexes_inner, item_and_vtable_index_full, item_index,
    populate_dev_vtables_and_drop_glues, vtable_index,
};
#[cfg(test)]
pub(super) use super::monolithic::{
    ActiveSoaHelpers, EffectsState, JirShellSnapshot, LaneCore, LaneIndexes, OptPristine,
    PruneDropsAssumptions, ReprState, Speculation, SpeculativeTier,
};
#[cfg(test)]
pub(super) use super::phase_c::{
    build_funcs, from_hoist_rows, lower_all, lower_all_streaming, to_hoist_rows, Ctx, Decl,
    LowerAllCx, PhaseCRow,
};
#[cfg(test)]
pub(super) use super::stage6_synth::make_generated_link_item;
#[cfg(test)]
pub(super) use crate::lower::js::host::ItemIndex;
#[cfg(test)]
pub(super) use crate::plan::native_types::ReprOutcome;

/// Release-mode fixtures inject a lowering decline to exercise the ordinary retry path.
fn abi_fault() -> Option<String> {
    crate::env::read_knob(crate::env::EnvKnob::JirAbiFault).filter(|item| !item.is_empty())
}

#[cfg(test)]
pub(crate) fn run(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
) -> LaneRun {
    let default_cgu = crate::link::partition::CguPartitionMap::default();
    if crate::link::thin_lto_enabled(opts) {
        let cache_dir = crate::link::partition::active_cache_dir_for_thin_lto(opts);
        return run_thin_lto_lane(
            dcx,
            table,
            reachable,
            opts,
            crate::link::DevirtWorldPolicy::WholeProgram,
            cache_dir.as_deref(),
            &default_cgu,
            None,
        )
        .lane_run;
    }
    if let Some(cache_dir) = crate::link::partition::active_cache_dir(opts) {
        return run_partitioned_baseline_lane(
            dcx,
            table,
            reachable,
            opts,
            &cache_dir,
            &default_cgu,
            None,
        )
        .lane_run;
    }
    if opts.is_optimized() {
        run_monolithic_opt(
            dcx,
            table,
            reachable,
            opts,
            crate::link::DevirtWorldPolicy::WholeProgram,
        )
        .lane_run
    } else {
        run_monolithic_dev(
            dcx,
            table,
            reachable,
            opts,
            crate::link::DevirtWorldPolicy::WholeProgram,
        )
        .lane_run
    }
}

pub(crate) fn run_monolithic_dev(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    devirt_policy: crate::link::DevirtWorldPolicy,
) -> LaneOutput {
    let fault = abi_fault();
    LaneOutput {
        lane_run: run_with_opts_and_policy(
            dcx,
            table,
            reachable,
            opts,
            devirt_policy,
            fault.as_deref(),
        ),
        box_sym_prescan: crate::link::BoxSymPrescan::NotScanned,
        lex_facts: BTreeMap::new(),
        root_item_ids: BTreeMap::new(),
    }
}

pub(crate) fn run_monolithic_opt(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    devirt_policy: crate::link::DevirtWorldPolicy,
) -> LaneOutput {
    let fault = abi_fault();
    LaneOutput {
        lane_run: run_with_opts_and_policy(
            dcx,
            table,
            reachable,
            opts,
            devirt_policy,
            fault.as_deref(),
        ),
        box_sym_prescan: crate::link::BoxSymPrescan::NotScanned,
        lex_facts: BTreeMap::new(),
        root_item_ids: BTreeMap::new(),
    }
}

pub(crate) fn run_partitioned_baseline_lane(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    cache_dir: &std::path::Path,
    cgu_map: &crate::link::partition::CguPartitionMap,
    caches: Option<&crate::daemon::LinkCaches>,
) -> LaneOutput {
    let (lane_run, lex_facts, root_item_ids) =
        run_partitioned_baseline_with_cgu(dcx, table, reachable, opts, cache_dir, cgu_map, caches);
    LaneOutput {
        lane_run,
        box_sym_prescan: crate::link::BoxSymPrescan::NotScanned,
        lex_facts,
        root_item_ids,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "ThinLTO lane entry carries link world, devirt policy, disk cache dir, CGU map, and daemon caches"
)]
pub(crate) fn run_thin_lto_lane(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    reachable: &[JsName],
    opts: &Opts,
    devirt_policy: crate::link::DevirtWorldPolicy,
    cache_dir: Option<&std::path::Path>,
    cgu_map: &crate::link::partition::CguPartitionMap,
    caches: Option<&crate::daemon::LinkCaches>,
) -> LaneOutput {
    let (lane_run, needs_box_sym_non_enum, lex_facts, root_item_ids) = run_thin_lto_lane_with_cgu(
        dcx,
        table,
        reachable,
        opts,
        devirt_policy,
        cache_dir,
        cgu_map,
        caches,
    );
    let box_sym_prescan = if needs_box_sym_non_enum {
        crate::link::BoxSymPrescan::NeedsNonEnumerable
    } else {
        crate::link::BoxSymPrescan::BodiesSafe
    };
    LaneOutput {
        lane_run,
        box_sym_prescan,
        lex_facts,
        root_item_ids,
    }
}

#[cfg(test)]
#[path = "driver_tests.rs"]
mod driver_tests;
