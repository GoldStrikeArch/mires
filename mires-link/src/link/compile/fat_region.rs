//! Region-scoped `fat_str` partition installation, synthetic clone/adapter allocation,
//! vtable remapping, and fast `Uint8Array` / `NativeString` bridge `NativeBody` installation.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::analysis::byte_views::{ByteViewMode, ByteViewPlan};
use crate::analysis::heap::HeapPlan;
use crate::analysis::host_str_region::{HostBridgeKind, HostStrRegion, HostToBytesAdapter};
use crate::analysis::str_provenance::{ActiveFatStrRegion, FatStrRegion};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{OpKind, RCallee, VerifiedFunc};
use crate::jir::semantic::{
    Body, BodySemantic, CallSemantic, DefinitionId, ItemId, StandardOperation, VtableMethod,
};
use crate::jsast;
use crate::lower::bstr::{
    build_fat_str_fast_op_body, build_fat_str_nstr_bridge_body, fat_slice_to_bstr,
    is_fat_str_bridged_nstr_op, FatStrFnRole, FatStrOptCtx,
};
use crate::lower::js::host::ItemIndex;
use crate::lower::js::unsize::VtableIndex;
use crate::lower::StrWireRepr;
use crate::opts::Opts;
use crate::plan::abi_flat::AbiPlan;
use crate::plan::native_types::NativeBody;

use super::driver::TableUndoLog;
use super::report::LaneHostStrMode;

/// Synthetic `DefinitionId::crate_id` namespace reserved for fat-region clones and adapters.
const FAT_CLONE_CRATE_ID: u64 = u64::MAX - 2;

/// State owned by an active region-scoped `fat_str` partition (`fat_items` lowered with
/// `fat_str = true`, remaining items lowered with `fat_str = false`).
#[derive(Default)]
pub(crate) struct ActiveFatRegion {
    pub(crate) fat_items: BTreeSet<JsName>,
    pub(crate) added_items: BTreeSet<JsName>,
    pub(crate) added_item_ids: Vec<ItemId>,
    pub(crate) fat_call_retargets: crate::lower::CallRetargets,
    pub(crate) bstr_call_retargets: crate::lower::CallRetargets,
    pub(crate) fat_vtables: Option<VtableIndex>,
    pub(crate) abi_excluded_ids: BTreeSet<ItemId>,
}

/// State owned by an active partitioned `HostUtf16` string region (`host_items` lowered with
/// `StrWireRepr::HostUtf16`, remaining items lowered with `StrWireRepr::Bytes`, and direct
/// `H -> B` string-carrying edges routed through `$h2b` adapters).
#[derive(Default)]
pub(crate) struct ActiveHostRegionInstalled {
    pub(crate) host_items: BTreeSet<JsName>,
    pub(crate) added_items: BTreeSet<JsName>,
    pub(crate) host_call_retargets: crate::lower::CallRetargets,
    pub(crate) abi_excluded_ids: BTreeSet<ItemId>,
}

/// Installed region-scoped string representation partition: uniform default (`Bytes` or
/// `FatSlice`), partitioned `FatSlice` vs `Bytes`, whole-program `HostUtf16`, or partitioned
/// `HostUtf16` vs `Bytes`.
#[derive(Default)]
pub(crate) enum InstalledFatRegion {
    #[default]
    Disabled,
    Active(Box<ActiveFatRegion>),
    HostUtf16Whole,
    HostUtf16Partition(Box<ActiveHostRegionInstalled>),
}

impl InstalledFatRegion {
    pub(crate) fn is_enabled(&self) -> bool {
        !matches!(self, Self::Disabled)
    }

    pub(crate) fn is_fat_partition(&self) -> bool {
        matches!(self, Self::Active(_))
    }

    pub(crate) fn host_str_mode(&self) -> LaneHostStrMode {
        match self {
            Self::HostUtf16Whole => LaneHostStrMode::WholeProgram,
            Self::HostUtf16Partition(active) => {
                LaneHostStrMode::Partitioned(active.host_items.clone())
            }
            Self::Disabled | Self::Active(_) => LaneHostStrMode::Off,
        }
    }

    pub(crate) fn has_added_items(&self) -> bool {
        match self {
            Self::Active(active) => !active.added_items.is_empty(),
            Self::HostUtf16Partition(active) => !active.added_items.is_empty(),
            Self::Disabled | Self::HostUtf16Whole => false,
        }
    }

    pub(crate) fn added_items(&self) -> impl Iterator<Item = &JsName> {
        let items = match self {
            Self::Active(active) => Some(&active.added_items),
            Self::HostUtf16Partition(active) => Some(&active.added_items),
            Self::Disabled | Self::HostUtf16Whole => None,
        };
        items.into_iter().flat_map(|set| set.iter())
    }

    pub(crate) fn added_item_ids(&self) -> &[ItemId] {
        match self {
            Self::Active(active) => &active.added_item_ids,
            Self::Disabled | Self::HostUtf16Whole | Self::HostUtf16Partition(_) => &[],
        }
    }

    pub(crate) fn abi_excluded_ids(&self) -> impl Iterator<Item = ItemId> + '_ {
        let ids = match self {
            Self::Active(active) => Some(&active.abi_excluded_ids),
            Self::HostUtf16Partition(active) => Some(&active.abi_excluded_ids),
            Self::Disabled | Self::HostUtf16Whole => None,
        };
        ids.into_iter().flat_map(|set| set.iter().copied())
    }

    pub(crate) fn str_repr_for(
        &self,
        name: &JsName,
        default_fat_str: bool,
        plan: Option<&AbiPlan>,
    ) -> StrWireRepr {
        match self {
            Self::Disabled => StrWireRepr::from_fat(default_fat_str),
            Self::Active(active) => {
                let is_fat = active.fat_items.contains(name)
                    || plan
                        .and_then(|p| p.clones().get(name))
                        .is_some_and(|src| active.fat_items.contains(src));
                StrWireRepr::from_fat(is_fat)
            }
            Self::HostUtf16Whole => StrWireRepr::HostUtf16,
            Self::HostUtf16Partition(active) => {
                let is_host = active.host_items.contains(name)
                    || plan
                        .and_then(|p| p.clones().get(name))
                        .is_some_and(|src| active.host_items.contains(src));
                if is_host {
                    StrWireRepr::HostUtf16
                } else {
                    StrWireRepr::Bytes
                }
            }
        }
    }

    pub(crate) fn host_str_mask(&self) -> crate::plan::bstr_abi::HostStrMask<'_> {
        match self {
            Self::HostUtf16Whole => crate::plan::bstr_abi::HostStrMask::WholeProgram,
            Self::HostUtf16Partition(active) => {
                crate::plan::bstr_abi::HostStrMask::Partition(&active.host_items)
            }
            Self::Disabled | Self::Active(_) => crate::plan::bstr_abi::HostStrMask::None,
        }
    }

    pub(crate) fn is_fat(
        &self,
        name: &JsName,
        default_fat_str: bool,
        plan: Option<&AbiPlan>,
    ) -> bool {
        self.str_repr_for(name, default_fat_str, plan).is_fat()
    }

    pub(crate) fn vtables_for<'a>(
        &'a self,
        is_fat: bool,
        default_vtables: &'a VtableIndex,
    ) -> &'a VtableIndex {
        if let Self::Active(active) = self {
            if is_fat {
                return active.fat_vtables.as_ref().unwrap_or(default_vtables);
            }
        }
        default_vtables
    }

    pub(crate) fn merged_retargets_for(
        &self,
        repr: StrWireRepr,
        plan_retargets: &crate::lower::CallRetargets,
    ) -> Option<crate::lower::CallRetargets> {
        let base = match self {
            Self::Active(active) => {
                if repr.is_fat() {
                    &active.fat_call_retargets
                } else {
                    &active.bstr_call_retargets
                }
            }
            Self::HostUtf16Partition(active) if repr.is_host_utf16() => &active.host_call_retargets,
            Self::Disabled | Self::HostUtf16Whole | Self::HostUtf16Partition(_) => return None,
        };
        if base.is_empty() {
            return None;
        }
        let mut merged = base.clone();
        for (&id, target) in plan_retargets {
            merged.insert(id, target.clone());
        }
        Some(merged)
    }
}

/// Mutable lane driver state threaded into [`install_fat_region_and_bodies`].
pub(crate) struct FatRegionEnv<'a> {
    pub(crate) table: &'a mut BTreeMap<JsName, LinkItem>,
    pub(crate) defined: &'a mut BTreeSet<JsName>,
    pub(crate) live: &'a mut BTreeSet<JsName>,
    pub(crate) names: &'a mut Vec<JsName>,
    pub(crate) items: &'a mut ItemIndex,
    pub(crate) vtables: &'a VtableIndex,
    pub(crate) byte_views: ByteViewPlan,
    pub(crate) heap: &'a mut HeapPlan,
    pub(crate) fat_str: bool,
    pub(crate) opts: &'a Opts,
}

/// Payload installed alongside a cloned [`LinkItem`].
enum ClonePayload<S> {
    /// A cloned verified JIR-R [`VerifiedFunc`] whose `item` is rewritten to the synthetic `ItemId`.
    Func(VerifiedFunc<S>),
    /// A synthesized JS [`NativeBody`] (clears `entry.standard` and excludes from flat ABI).
    Native(NativeBody),
}

/// Allocates collision-free synthetic clone/adapter names and [`ItemId`]s and registers cloned
/// [`LinkItem`]s into `table`, `items`, `funcs`/`repr_bodies`, and an active region partition.
struct CloneInstaller<'a> {
    table: &'a mut BTreeMap<JsName, LinkItem>,
    defined: &'a BTreeSet<JsName>,
    items: &'a mut ItemIndex,
    active: Option<Box<ActiveFatRegion>>,
    next_hash: u64,
}

impl<'a> CloneInstaller<'a> {
    fn new(
        table: &'a mut BTreeMap<JsName, LinkItem>,
        defined: &'a BTreeSet<JsName>,
        items: &'a mut ItemIndex,
    ) -> Self {
        Self {
            table,
            defined,
            items,
            active: None,
            next_hash: 1,
        }
    }

    fn into_installed(self) -> InstalledFatRegion {
        match self.active {
            Some(active) => InstalledFatRegion::Active(active),
            None => InstalledFatRegion::Disabled,
        }
    }

    fn activate(&mut self) -> &mut ActiveFatRegion {
        self.active
            .get_or_insert_with(|| Box::new(ActiveFatRegion::default()))
    }

    fn is_region_active(&self) -> bool {
        self.active.is_some()
    }

    fn fresh_name(&mut self, base: &JsName, suffix: &str) -> JsName {
        let mut candidate = JsName::new(format!("{}${suffix}", base.as_str()));
        while self.table.contains_key(&candidate) || self.defined.contains(&candidate) {
            self.next_hash += 1;
            candidate = JsName::new(format!("{}${suffix}{}", base.as_str(), self.next_hash));
        }
        candidate
    }

    fn fresh_item_id(&mut self) -> ItemId {
        loop {
            let id = ItemId {
                definition: DefinitionId {
                    crate_id: FAT_CLONE_CRATE_ID,
                    local_hash: self.next_hash,
                },
                instantiation: 0,
            };
            self.next_hash += 1;
            if !self.items.contains_key(&id) {
                return id;
            }
        }
    }

    /// Clones `orig_name` under a fresh `{orig_name}${suffix}` name and synthetic `ItemId`,
    /// registering its `LinkItem`, `ItemIndex` entry, `VerifiedFunc`/`NativeBody`, and
    /// `fat_call_retargets`. Requires an active region partition.
    fn install_synthetic_clone<S>(
        &mut self,
        orig_name: &JsName,
        orig_id: Option<ItemId>,
        suffix: &str,
        payload: ClonePayload<S>,
        funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
        repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    ) -> Option<(JsName, ItemId)> {
        if !self.is_region_active() {
            return None;
        }
        let orig_item = self.table.get(orig_name)?.clone();
        let clone_name = self.fresh_name(orig_name, suffix);
        let synth_id = self.fresh_item_id();

        let mut cloned_item = crate::plan::native_types::clone_link_item(orig_item, &clone_name);
        cloned_item.jir.set_body_item_id(synth_id);
        if let Some(summary) = cloned_item.jir.summary_mut() {
            summary.key.item = Some(synth_id);
        }

        let active = self.active.as_deref_mut()?;
        let is_native = matches!(payload, ClonePayload::Native(_));
        if let Some(oid) = orig_id {
            if let Some(mut entry) = self.items.get(&oid).cloned() {
                entry.name = clone_name.as_str().to_owned();
                if is_native {
                    entry.standard = None;
                }
                self.items.insert(synth_id, entry);
                active.added_item_ids.push(synth_id);
            }
        }

        self.table.insert(clone_name.clone(), cloned_item);
        match payload {
            ClonePayload::Func(cloned_func) => {
                funcs.insert(clone_name.clone(), Ok(cloned_func.with_item(synth_id)));
            }
            ClonePayload::Native(native_body) => {
                repr_bodies.insert(clone_name.clone(), native_body);
                active.abi_excluded_ids.insert(synth_id);
            }
        }

        active.fat_items.insert(clone_name.clone());
        active.added_items.insert(clone_name.clone());
        active
            .fat_call_retargets
            .insert(synth_id, clone_name.clone());
        Some((clone_name, synth_id))
    }

    /// Installs a thin `$b2f` boundary entry adapter converting a `!R` byte-string argument to a
    /// fat slice before calling `entry_name`.
    fn install_entry_adapter(
        &mut self,
        entry_name: &JsName,
        entry_id: ItemId,
        adapter_body: NativeBody,
        repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    ) {
        if !self.is_region_active() {
            return;
        }
        let Some(entry_item) = self.table.get(entry_name).cloned() else {
            return;
        };
        let adapter_name = self.fresh_name(entry_name, "b2f");
        let adapter_item = crate::plan::native_types::clone_link_item(entry_item, &adapter_name);
        self.table.insert(adapter_name.clone(), adapter_item);
        repr_bodies.insert(adapter_name.clone(), adapter_body);
        if let Some(active) = self.active.as_deref_mut() {
            active.fat_items.insert(adapter_name.clone());
            active.added_items.insert(adapter_name.clone());
            active.bstr_call_retargets.insert(entry_id, adapter_name);
            active.abi_excluded_ids.insert(entry_id);
        }
    }
}

/// Builds a thin parameter-forwarding adapter `NativeBody` that transforms parameter
/// `str_param_idx` via `convert_str` before invoking `target_name`.
fn build_str_param_adapter_body(
    target_name: &JsName,
    param_count: usize,
    str_param_idx: usize,
    has_loc: bool,
    mut convert_str: impl FnMut(jsast::Expr) -> jsast::Expr,
) -> NativeBody {
    let mut params: Vec<String> = (0..param_count).map(|i| format!("$p{i}")).collect();
    let mut call_args: Vec<jsast::Expr> = (0..param_count)
        .map(|i| {
            let p = jsast::id(format!("$p{i}"));
            if i == str_param_idx {
                convert_str(p)
            } else {
                p
            }
        })
        .collect();
    if has_loc {
        params.push("$loc".to_owned());
        call_args.push(jsast::id("$loc"));
    }
    NativeBody {
        parameters: params,
        statements: vec![jsast::ret(jsast::call(
            jsast::id(target_name.as_str()),
            call_args,
        ))],
    }
}

/// Retargets direct `Call` (and optionally `Drop`) `ItemId`s inside `fat_items` functions from
/// original callee IDs/names to their synthetic `$fstr`/`$f2b` clone IDs.
fn retarget_fat_item_calls<S>(
    fat_items: &BTreeSet<JsName>,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    id_retargets: &BTreeMap<ItemId, ItemId>,
    name_retargets: &BTreeMap<JsName, ItemId>,
    include_drops: bool,
) {
    if name_retargets.is_empty() && id_retargets.is_empty() {
        return;
    }
    for fname in fat_items {
        if !include_drops && repr_bodies.contains_key(fname) {
            continue;
        }
        let Some(Ok(func)) = funcs.get_mut(fname) else {
            continue;
        };
        let Some(interns) = table.get(fname).and_then(|i| i.jir.interns()) else {
            continue;
        };
        let remap = |item: ItemId, link_name| {
            id_retargets.get(&item).copied().or_else(|| {
                interns
                    .str(link_name)
                    .and_then(|target_str| name_retargets.get(target_str).copied())
            })
        };
        func.retarget_direct_items(remap, |item, link_name| {
            include_drops.then(|| remap(item, link_name)).flatten()
        });
    }
}

/// Remaps `$fstr`-cloned methods and supertrait vtables inside a single vtable [`LinkItem`].
fn remap_vtable_item(
    vt_item: &mut LinkItem,
    clone_name_map: &BTreeMap<JsName, (JsName, ItemId)>,
    vtable_clone_names: &BTreeMap<JsName, JsName>,
) {
    let Some(orig_interns) = vt_item.jir.interns().cloned() else {
        return;
    };
    let mut new_interns = orig_interns;
    let mut changed = false;
    if let Some(vtable) = vt_item.jir.body_mut().and_then(Body::as_vtable_mut) {
        if let Some(d) = &mut vtable.drop_in_place {
            if let Some(mname) = new_interns.str(d.link_name).map(str::to_owned) {
                let key = JsName::new(mname);
                if let Some((clone_n, clone_id)) = clone_name_map.get(&key) {
                    d.item = *clone_id;
                    d.link_name = new_interns.intern_str(clone_n.as_str());
                    changed = true;
                }
            }
        }
        for entry in &mut vtable.methods {
            match entry {
                VtableMethod::Method(d) => {
                    if let Some(mname) = new_interns.str(d.link_name).map(str::to_owned) {
                        let key = JsName::new(mname);
                        if let Some((clone_n, clone_id)) = clone_name_map.get(&key) {
                            d.item = *clone_id;
                            d.link_name = new_interns.intern_str(clone_n.as_str());
                            changed = true;
                        }
                    }
                }
                VtableMethod::TraitVPtr(sv) => {
                    if let Some(sname) = new_interns.str(*sv).map(str::to_owned) {
                        let key = JsName::new(sname);
                        if let Some(clone_sv) = vtable_clone_names.get(&key) {
                            *sv = new_interns.intern_str(clone_sv.as_str());
                            changed = true;
                        }
                    }
                }
                VtableMethod::Vacant => {}
            }
        }
    }
    if changed {
        vt_item.jir.use_shared_interns(Arc::new(new_interns));
    }
}

/// Installs region-scoped `$fstr` clones, vtables, `$f2b`/`$b2f` boundary adapters, fast
/// `Uint8Array` `core::str` `NativeBody`s, and `&str`-crossing `NativeString` bridges without
/// recording a `TableUndoLog`.
pub(crate) fn install_fat_region_and_bodies_no_undo<S>(
    env: &mut FatRegionEnv<'_>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    region_plan: &FatStrRegion,
) -> (InstalledFatRegion, FatStrOptCtx) {
    install_fat_region_and_bodies(env, funcs, repr_bodies, region_plan, None)
}

/// Installs region-scoped `$fstr` clones, vtables, `$f2b`/`$b2f` boundary adapters, fast
/// `Uint8Array` `core::str` `NativeBody`s, and `&str`-crossing `NativeString` bridges.
pub(super) fn install_fat_region_and_bodies<S>(
    env: &mut FatRegionEnv<'_>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    region_plan: &FatStrRegion,
    mut table_undo: Option<&mut TableUndoLog>,
) -> (InstalledFatRegion, FatStrOptCtx) {
    let passes = crate::opt::pass_config::PassConfig::from_opts(env.opts);
    if !env.fat_str || !passes.is_optimized() || !passes.bstr_opt() {
        return (InstalledFatRegion::default(), FatStrOptCtx::default());
    }

    let mut opt_ctx = FatStrOptCtx::default();
    let offered_set: BTreeSet<JsName> = env.names.iter().cloned().collect();

    let installed = {
        let mut installer = CloneInstaller::new(env.table, env.defined, env.items);

        // 0. If region-scoped `fat_str` is enabled, install `$fstr` clones for shared downward
        //    callees, clone shared `&str`-carrying vtables, install `$f2b`/`$b2f` adapters, and
        //    retarget `R` calls/drops to the `$fstr` clones.
        if let FatStrRegion::Active(active_region) = region_plan {
            install_region_partition(
                &mut installer,
                env.vtables,
                funcs,
                repr_bodies,
                active_region,
                &mut opt_ctx,
                &mut table_undo,
            );
        }

        // 1. Record authenticated `core::char::encode_utf8_raw*` names (and `$fstr` clones)
        //    for constant-char `starts_with`/`ends_with`/`eq` folding inside `fat_str` items.
        record_encode_utf8_names(installer.items, &mut opt_ctx);

        // Helper maps for region-scoped mode: retarget `R` calls to dedicated `$fstr` `NativeBody`
        // clones so `!R` callers never invoke fat-slice bodies.
        let mut std_retargets = FatStdRetargets::default();

        // 2. Install fast `Uint8Array` fat-slice `NativeBody`s for all live `is_fast_str_op()`
        //    items when Tier A typed heap is active and raw byte views are absent.
        let fast_direct_bytes = env.heap.typed_heap_enabled
            && !env.heap.non_rc_raw_alloc_reachable()
            && env.byte_views.mode() != ByteViewMode::RawByteDerefs;
        opt_ctx.fast_direct_bytes = fast_direct_bytes;
        opt_ctx.track_string_capacity = env.heap.string_capacity_observed;
        if fast_direct_bytes {
            install_fast_str_op_bodies(
                &mut installer,
                env.live,
                &offered_set,
                funcs,
                repr_bodies,
                &mut opt_ctx,
                &mut std_retargets,
            );
        }

        // 3. Bridge the 10 `&str`-crossing `NativeString` operations inside `fat_str = true`
        //    functions (`fat_items` when region-scoped, or all functions when whole-program).
        if env.heap.native_string_enabled {
            install_nstr_bridges(
                &mut installer,
                env.live,
                &offered_set,
                env.heap,
                funcs,
                repr_bodies,
                &mut opt_ctx,
                &mut std_retargets,
            );
        }

        // Retarget calls inside `fat_items` to the dedicated `$fstr` fast-str and bridge clones.
        if let Some(active) = installer.active.as_deref() {
            retarget_fat_item_calls(
                &active.fat_items,
                installer.table,
                funcs,
                repr_bodies,
                &std_retargets.by_id,
                &std_retargets.by_name,
                false,
            );
        }
        installer.into_installed()
    };

    // Register all added region items (`$fstr` clones, vtables, `$b2f` adapters, bridges).
    if installed.has_added_items() {
        for added in installed.added_items() {
            env.names.push(added.clone());
            env.defined.insert(added.clone());
            env.live.insert(added.clone());
        }
        env.names.sort();
        env.names.dedup();
    }

    (installed, opt_ctx)
}

fn install_region_partition<S>(
    installer: &mut CloneInstaller<'_>,
    default_vtables: &VtableIndex,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    region_plan: &ActiveFatStrRegion,
    opt_ctx: &mut FatStrOptCtx,
    table_undo: &mut Option<&mut TableUndoLog>,
) {
    {
        let active = installer.activate();
        active
            .fat_items
            .extend(region_plan.fat_only.iter().cloned());
        active
            .fat_items
            .extend(region_plan.fat_statics.iter().cloned());
        active
            .fat_items
            .extend(region_plan.fat_only_vtables.iter().cloned());
    }

    // Allocate `$fstr` clones for shared downward callees.
    let mut clone_name_map: BTreeMap<JsName, (JsName, ItemId)> = BTreeMap::new();
    let mut orig_id_to_clone: BTreeMap<ItemId, ItemId> = BTreeMap::new();
    let mut orig_name_to_clone: BTreeMap<JsName, ItemId> = BTreeMap::new();
    for orig_name in &region_plan.shared_clones {
        let Some(Ok(orig_func)) = funcs.get(orig_name).cloned() else {
            continue;
        };
        let orig_id = orig_func.item;
        if let Some((clone_name, synth_id)) = installer.install_synthetic_clone(
            orig_name,
            Some(orig_id),
            "fstr",
            ClonePayload::Func(orig_func),
            funcs,
            repr_bodies,
        ) {
            opt_ctx.vtable_remaps.insert(
                orig_name.as_str().to_owned(),
                clone_name.as_str().to_owned(),
            );
            clone_name_map.insert(orig_name.clone(), (clone_name, synth_id));
            orig_id_to_clone.insert(orig_id, synth_id);
            orig_name_to_clone.insert(orig_name.clone(), synth_id);
        }
    }

    // Allocate `$fstr` names for shared `&str`-carrying vtables.
    let mut vtable_clone_names: BTreeMap<JsName, JsName> = BTreeMap::new();
    for vt_name in &region_plan.shared_vtables {
        let clone_vt = installer.fresh_name(vt_name, "fstr");
        vtable_clone_names.insert(vt_name.clone(), clone_vt.clone());
        opt_ctx
            .vtable_remaps
            .insert(vt_name.as_str().to_owned(), clone_vt.as_str().to_owned());
    }

    // Remap `fat_only_vtables` in place in `table`.
    for vt_name in &region_plan.fat_only_vtables {
        if let Some(vt_item) = installer.table.get_mut(vt_name) {
            if let Some(log) = table_undo.as_deref_mut() {
                if let Some(body) = vt_item.jir.body() {
                    log.record_body(vt_name, body.clone());
                }
            }
            remap_vtable_item(vt_item, &clone_name_map, &vtable_clone_names);
        }
    }

    // Clone and remap `shared_vtables` into `table` and build `fat_vtables` index.
    if !vtable_clone_names.is_empty() {
        let mut fat_vt_idx = default_vtables.clone();
        for (orig_vt, clone_vt) in &vtable_clone_names {
            if let Some(orig_item) = installer.table.get(orig_vt).cloned() {
                let mut cloned_vt = crate::plan::native_types::clone_link_item(orig_item, clone_vt);
                remap_vtable_item(&mut cloned_vt, &clone_name_map, &vtable_clone_names);
                if let Some(vtable) = cloned_vt.jir.body().and_then(Body::as_vtable) {
                    fat_vt_idx.insert(
                        (vtable.concrete, vtable.trait_ref),
                        clone_vt.as_str().to_owned(),
                    );
                }
                installer.table.insert(clone_vt.clone(), cloned_vt);
                let active = installer.activate();
                active.fat_items.insert(clone_vt.clone());
                active.added_items.insert(clone_vt.clone());
            }
        }
        installer.activate().fat_vtables = Some(fat_vt_idx);
    }

    // Install thin `$f2b` downward exit adapters for large shared single-`&str`-param
    // callees kept in `!R` (`fat_str = false`).
    for (exit_name, &str_param_idx) in &region_plan.exit_str_params {
        let Some(Ok(exit_func)) = funcs.get(exit_name) else {
            continue;
        };
        let exit_id = exit_func.item;
        let adapter_body = build_str_param_adapter_body(
            exit_name,
            exit_func.sig.arguments.len(),
            str_param_idx,
            exit_func.sig.abi.caller_location,
            fat_slice_to_bstr,
        );
        if let Some((_, synth_id)) = installer.install_synthetic_clone(
            exit_name,
            Some(exit_id),
            "f2b",
            ClonePayload::Native(adapter_body),
            funcs,
            repr_bodies,
        ) {
            installer.activate().abi_excluded_ids.insert(exit_id);
            orig_id_to_clone.insert(exit_id, synth_id);
            orig_name_to_clone.insert(exit_name.clone(), synth_id);
        }
    }

    // Retarget direct calls and drops inside all `fat_items` functions from `orig_id`
    // (or `orig_name`) -> `clone_id` so `fat_items` exclusively call `$fstr` clones and
    // `$f2b` exit adapters.
    if let Some(active) = installer.active.as_deref() {
        retarget_fat_item_calls(
            &active.fat_items,
            installer.table,
            funcs,
            repr_bodies,
            &orig_id_to_clone,
            &orig_name_to_clone,
            true,
        );
    }

    // Install thin `$b2f` boundary entry adapters for any `!R -> R` entry with 1 `&str` param.
    for (entry_name, &str_param_idx) in &region_plan.entry_str_params {
        let Some(Ok(entry_func)) = funcs.get(entry_name) else {
            continue;
        };
        let entry_id = entry_func.item;
        let adapter_body = build_str_param_adapter_body(
            entry_name,
            entry_func.sig.arguments.len(),
            str_param_idx,
            entry_func.sig.abi.caller_location,
            |p| jsast::rt_call("bstr_bytes", vec![p]),
        );
        installer.install_entry_adapter(entry_name, entry_id, adapter_body, repr_bodies);
    }
}

fn record_encode_utf8_names(items: &ItemIndex, opt_ctx: &mut FatStrOptCtx) {
    for entry in items.values() {
        if !entry.is_core {
            continue;
        }
        let is_encode_utf8 = entry
            .name
            .starts_with("core$char$methods$encode_utf8_raw$h")
            || entry
                .name
                .starts_with("core$char$methods$encode_utf8_raw_unchecked$h")
            || entry.name.starts_with("core$char$encode_utf8_raw$h")
            || entry
                .name
                .starts_with("core$char$encode_utf8_raw_unchecked$h")
            || entry.name.starts_with("core$char$methods$encode_utf8$h");
        if is_encode_utf8 {
            opt_ctx.register_role(entry.name.clone(), FatStrFnRole::EncodeUtf8);
            if let Some(cloned) = opt_ctx.vtable_remaps.get(&entry.name).cloned() {
                opt_ctx.register_role(cloned, FatStrFnRole::EncodeUtf8);
            }
        }
    }
}

/// Retarget maps for region-scoped `$fstr` fast-str and `NativeString` bridge clones.
#[derive(Default)]
struct FatStdRetargets {
    by_name: BTreeMap<JsName, ItemId>,
    by_id: BTreeMap<ItemId, ItemId>,
}

fn install_fast_str_op_bodies<S>(
    installer: &mut CloneInstaller<'_>,
    live: &BTreeSet<JsName>,
    offered_set: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    opt_ctx: &mut FatStrOptCtx,
    retargets: &mut FatStdRetargets,
) {
    let mut fast_ops = Vec::new();
    for (name, item) in installer.table.iter() {
        if !live.contains(name) || !offered_set.contains(name) || repr_bodies.contains_key(name) {
            continue;
        }
        let Some(body_ref) = item.jir.body_ref() else {
            continue;
        };
        let Some(BodySemantic::Standard(op)) = body_ref.semantic() else {
            continue;
        };
        if !op.is_fast_str_op() {
            continue;
        }
        if let Some((native_body, cmp_variants)) = build_fat_str_fast_op_body(op, item, body_ref) {
            fast_ops.push((name.clone(), body_ref.item(), op, native_body, cmp_variants));
        }
    }

    for (name, orig_id, op, native_body, cmp_variants) in fast_ops {
        let installed_name = if installer.is_region_active() {
            let Some((clone_name, synth_id)) = installer.install_synthetic_clone(
                &name,
                Some(orig_id),
                "fstr",
                ClonePayload::Native(native_body),
                funcs,
                repr_bodies,
            ) else {
                continue;
            };
            retargets.by_name.insert(name, synth_id);
            retargets.by_id.insert(orig_id, synth_id);
            clone_name
        } else {
            repr_bodies.insert(name.clone(), native_body);
            name
        };
        match op {
            StandardOperation::BstrEq => {
                opt_ctx.register_role(installed_name.as_str().to_owned(), FatStrFnRole::StrEq);
            }
            StandardOperation::BstrCmp => {
                if let Some((less, equal, greater)) = cmp_variants {
                    opt_ctx.register_role(
                        installed_name.as_str().to_owned(),
                        FatStrFnRole::StrCmp {
                            less,
                            equal,
                            greater,
                        },
                    );
                }
            }
            StandardOperation::BstrStartsWith => {
                opt_ctx.register_role(
                    installed_name.as_str().to_owned(),
                    FatStrFnRole::StrStartsWith,
                );
            }
            StandardOperation::BstrEndsWith => {
                opt_ctx.register_role(
                    installed_name.as_str().to_owned(),
                    FatStrFnRole::StrEndsWith,
                );
            }
            _ => {}
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "installs bridged NativeString bodies and updates heap + region retarget maps"
)]
fn install_nstr_bridges<S>(
    installer: &mut CloneInstaller<'_>,
    live: &BTreeSet<JsName>,
    offered_set: &BTreeSet<JsName>,
    heap: &mut HeapPlan,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, Decline>>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    opt_ctx: &mut FatStrOptCtx,
    retargets: &mut FatStdRetargets,
) {
    let mut bridge_targets: BTreeMap<JsName, StandardOperation> = BTreeMap::new();
    let mut unbridgeable = false;
    if !installer.is_region_active() {
        for (name, item) in installer.table.iter() {
            if !live.contains(name) || !offered_set.contains(name) {
                continue;
            }
            if let Some(BodySemantic::Standard(op)) = item.jir.semantic() {
                if is_fat_str_bridged_nstr_op(op) {
                    bridge_targets.insert(name.clone(), op);
                }
            }
        }
    }
    for (fname, entry) in funcs.iter() {
        if repr_bodies.contains_key(fname)
            || installer
                .active
                .as_deref()
                .is_some_and(|active| !active.fat_items.contains(fname))
        {
            continue;
        }
        let Ok(func) = entry else { continue };
        let Some(interns) = installer
            .table
            .get(fname)
            .and_then(|item| item.jir.interns())
        else {
            continue;
        };
        for block in &func.blocks {
            for op in block.all_ops() {
                if let OpKind::Call {
                    callee,
                    semantic: CallSemantic::Standard(std_op),
                    ..
                } = &op.kind
                {
                    if !is_fat_str_bridged_nstr_op(*std_op) {
                        continue;
                    }
                    let RCallee::Direct { link_name, .. } = callee else {
                        unbridgeable = true;
                        continue;
                    };
                    let Some(target_str) = interns.str(*link_name) else {
                        unbridgeable = true;
                        continue;
                    };
                    let target_name = JsName::new(target_str.to_owned());
                    if !offered_set.contains(&target_name)
                        || !installer.table.contains_key(&target_name)
                    {
                        unbridgeable = true;
                        continue;
                    }
                    bridge_targets.entry(target_name).or_insert(*std_op);
                }
            }
        }
    }

    if unbridgeable {
        // Fail closed if any `&str`-crossing `NativeString` call cannot be routed to a
        // bridged `NativeBody` (e.g. under partial `lane_only` filtering).
        heap.native_string_enabled = false;
        return;
    }

    for (target_name, op) in bridge_targets {
        let installed_name = if installer.is_region_active() {
            let orig_id = installer
                .table
                .get(&target_name)
                .and_then(|item| item.jir.body_item_id());
            let Some((clone_name, synth_id)) = installer.install_synthetic_clone(
                &target_name,
                orig_id,
                "fstr",
                ClonePayload::Native(build_fat_str_nstr_bridge_body(
                    op,
                    heap.string_capacity_observed,
                )),
                funcs,
                repr_bodies,
            ) else {
                continue;
            };
            if let Some(oid) = orig_id {
                retargets.by_id.insert(oid, synth_id);
            }
            retargets.by_name.insert(target_name, synth_id);
            clone_name
        } else {
            if !repr_bodies.contains_key(&target_name) {
                repr_bodies.insert(
                    target_name.clone(),
                    build_fat_str_nstr_bridge_body(op, heap.string_capacity_observed),
                );
            }
            target_name
        };
        match op {
            StandardOperation::NativeStrAsStr | StandardOperation::StringAsStr => {
                opt_ctx.register_role(installed_name.as_str().to_owned(), FatStrFnRole::NstrAsStr);
            }
            StandardOperation::NativeStrFromStr => {
                opt_ctx.register_role(
                    installed_name.as_str().to_owned(),
                    FatStrFnRole::NstrFromStr,
                );
            }
            StandardOperation::NativeStrPushStr => {
                opt_ctx.register_role(
                    installed_name.as_str().to_owned(),
                    FatStrFnRole::NstrPushStr,
                );
            }
            _ => {}
        }
    }

    for (fname, entry) in funcs.iter_mut() {
        if repr_bodies.contains_key(fname)
            || installer
                .active
                .as_deref()
                .is_some_and(|active| !active.fat_items.contains(fname))
        {
            continue;
        }
        let Ok(func) = entry else { continue };
        func.map_call_semantics(|semantic| {
            if matches!(
                semantic,
                CallSemantic::Standard(std_op) if is_fat_str_bridged_nstr_op(*std_op)
            ) {
                *semantic = CallSemantic::Ordinary;
            }
        });
    }
}

/// Builds a thin `$h2b` boundary adapter `NativeBody` converting bare `&str`/`String`/`&String`
/// arguments from `HostUtf16` to `Bytes` (via `__rt.bstr_in`) before invoking `target_name`, and
/// converting any bare `&str`/`String` return value back to `HostUtf16` (via `__rt.bstr_out`).
fn build_host_to_bytes_adapter_body(target_name: &JsName, spec: &HostToBytesAdapter) -> NativeBody {
    let mut parameters: Vec<String> = (0..spec.params.len()).map(|i| format!("$p{i}")).collect();
    let mut statements = Vec::new();
    let mut call_args = Vec::with_capacity(spec.params.len() + usize::from(spec.caller_location));
    for (i, &kind) in spec.params.iter().enumerate() {
        let p = jsast::id(format!("$p{i}"));
        match kind {
            HostBridgeKind::Pass => call_args.push(p),
            HostBridgeKind::StrRef => {
                call_args.push(jsast::rt_call("bstr_in", vec![p]));
            }
            HostBridgeKind::OwnedString | HostBridgeKind::SharedStringRef => {
                let s_name = format!("$hs{i}");
                let s_id = jsast::id(s_name.clone());
                statements.push(jsast::const_(
                    s_name,
                    jsast::rt_call("bstr_in", vec![jsast::member(p, "s")]),
                ));
                call_args.push(jsast::object_of(vec![
                    ("s", s_id.clone()),
                    ("cap", jsast::member(s_id, "length")),
                ]));
            }
        }
    }
    if spec.caller_location {
        parameters.push("$loc".to_owned());
        call_args.push(jsast::id("$loc"));
    }
    let call = jsast::call(jsast::id(target_name.as_str()), call_args);
    match spec.result {
        HostBridgeKind::Pass => {
            statements.push(jsast::ret(call));
        }
        HostBridgeKind::StrRef => {
            statements.push(jsast::ret(jsast::rt_call("bstr_out", vec![call])));
        }
        HostBridgeKind::OwnedString | HostBridgeKind::SharedStringRef => {
            let r_name = "$hr".to_owned();
            let r_id = jsast::id(r_name.clone());
            let s_name = "$hrs".to_owned();
            let s_id = jsast::id(s_name.clone());
            statements.push(jsast::const_(r_name, call));
            statements.push(jsast::const_(
                s_name,
                jsast::rt_call("bstr_out", vec![jsast::member(r_id, "s")]),
            ));
            statements.push(jsast::ret(jsast::object_of(vec![
                ("s", s_id.clone()),
                ("cap", jsast::member(s_id, "length")),
            ])));
        }
    }
    NativeBody {
        parameters,
        statements,
    }
}

/// Installs a whole-program or partitioned `HostUtf16` region plan, synthesizing `$h2b` boundary
/// adapters for direct `HostUtf16 -> Bytes` calls.
pub(crate) fn install_host_region_and_bodies(
    env: &mut FatRegionEnv<'_>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    plan: &HostStrRegion,
) -> InstalledFatRegion {
    match plan {
        HostStrRegion::Disabled => InstalledFatRegion::Disabled,
        HostStrRegion::WholeProgram => InstalledFatRegion::HostUtf16Whole,
        HostStrRegion::Partitioned(active_plan) => {
            let mut installed = Box::new(ActiveHostRegionInstalled {
                host_items: active_plan.host_items.clone(),
                ..ActiveHostRegionInstalled::default()
            });
            let mut counter = 1u64;
            for (callee_name, spec) in &active_plan.h2b_adapters {
                let Some(callee_item) = env.table.get(callee_name).cloned() else {
                    continue;
                };
                let Some(callee_id) = callee_item.jir.body_item_id() else {
                    return InstalledFatRegion::Disabled;
                };
                let mut adapter_name = JsName::new(format!("{}$h2b", callee_name.as_str()));
                while env.table.contains_key(&adapter_name) || env.defined.contains(&adapter_name) {
                    counter += 1;
                    adapter_name = JsName::new(format!("{}$h2b{}", callee_name.as_str(), counter));
                }
                let adapter_item =
                    crate::plan::native_types::clone_link_item(callee_item, &adapter_name);
                let adapter_body = build_host_to_bytes_adapter_body(callee_name, spec);
                env.table.insert(adapter_name.clone(), adapter_item);
                env.defined.insert(adapter_name.clone());
                env.live.insert(adapter_name.clone());
                env.names.push(adapter_name.clone());
                repr_bodies.insert(adapter_name.clone(), adapter_body);
                installed.added_items.insert(adapter_name.clone());
                installed
                    .host_call_retargets
                    .insert(callee_id, adapter_name);
                installed.abi_excluded_ids.insert(callee_id);
            }
            InstalledFatRegion::HostUtf16Partition(installed)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::repr::PreAbi;

    #[test]
    fn install_fat_region_and_bodies_no_undo_noop_when_disabled() {
        let mut table = BTreeMap::new();
        let mut defined = BTreeSet::new();
        let mut live = BTreeSet::new();
        let mut names = Vec::new();
        let mut items = ItemIndex::new();
        let vtables = VtableIndex::new();
        let mut heap = HeapPlan::default();
        let opts = Opts::default();
        let mut env = FatRegionEnv {
            table: &mut table,
            defined: &mut defined,
            live: &mut live,
            names: &mut names,
            items: &mut items,
            vtables: &vtables,
            byte_views: ByteViewPlan::default(),
            heap: &mut heap,
            fat_str: false,
            opts: &opts,
        };
        let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
        let mut repr_bodies = BTreeMap::new();
        let (installed, opt_ctx) = install_fat_region_and_bodies_no_undo(
            &mut env,
            &mut funcs,
            &mut repr_bodies,
            &FatStrRegion::Disabled,
        );
        assert!(!installed.is_enabled());
        assert!(!installed.has_added_items());
        assert!(installed.added_item_ids().is_empty());
        assert!(!opt_ctx.fast_direct_bytes);
    }
}
