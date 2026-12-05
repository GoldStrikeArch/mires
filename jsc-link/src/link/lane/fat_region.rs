//! Region-scoped `fat_str` partition installation, synthetic clone/adapter allocation,
//! vtable remapping, and fast `Uint8Array` / `NativeString` bridge `NativeBody` installation.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::HeapPlan;
use crate::analysis::str_provenance::FatStrRegion;
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::{Func, OpKind};
use crate::jir::semantic::{
    BodyKind, BodySemantic, CallSemantic, Callee, DefinitionId, DropGlue, ItemId,
    StandardOperation, VtableEntry,
};
use crate::jsast;
use crate::lower::bstr::{
    build_fat_str_fast_op_body, build_fat_str_nstr_bridge_body, fat_slice_to_bstr,
    is_fat_str_bridged_nstr_op, FatStrOptCtx,
};
use crate::lower::js::host::ItemIndex;
use crate::lower::js::unsize::VtableIndex;
use crate::opts::Opts;
use crate::plan::abi_flat::AbiPlan;
use crate::plan::native_types::NativeBody;

use super::driver::TableUndoLog;

/// Synthetic `DefinitionId::crate_id` namespace reserved for fat-region clones and adapters.
const FAT_CLONE_CRATE_ID: u64 = u64::MAX - 2;

/// Installed region-scoped `fat_str` partition (`fat_items` lowered with `fat_str = true`,
/// remaining items lowered with `fat_str = false`).
#[derive(Default)]
pub(super) struct InstalledFatRegion {
    pub(super) enabled: bool,
    pub(super) fat_items: BTreeSet<JsName>,
    pub(super) added_items: BTreeSet<JsName>,
    pub(super) added_item_ids: Vec<ItemId>,
    pub(super) fat_call_retargets: crate::lower::CallRetargets,
    pub(super) bstr_call_retargets: crate::lower::CallRetargets,
    pub(super) fat_vtables: Option<VtableIndex>,
    pub(super) abi_excluded_ids: BTreeSet<ItemId>,
}

impl InstalledFatRegion {
    pub(super) fn is_fat(
        &self,
        name: &JsName,
        default_fat_str: bool,
        plan: Option<&AbiPlan>,
    ) -> bool {
        if !self.enabled {
            return default_fat_str;
        }
        if self.fat_items.contains(name) {
            return true;
        }
        plan.and_then(|p| p.clones().get(name))
            .is_some_and(|src| self.fat_items.contains(src))
    }

    pub(super) fn vtables_for<'a>(
        &'a self,
        is_fat: bool,
        default_vtables: &'a VtableIndex,
    ) -> &'a VtableIndex {
        if self.enabled && is_fat {
            self.fat_vtables.as_ref().unwrap_or(default_vtables)
        } else {
            default_vtables
        }
    }

    pub(super) fn merged_retargets(
        &self,
        is_fat: bool,
        plan_retargets: &crate::lower::CallRetargets,
    ) -> Option<crate::lower::CallRetargets> {
        if !self.enabled {
            return None;
        }
        let base = if is_fat {
            &self.fat_call_retargets
        } else {
            &self.bstr_call_retargets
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
pub(super) struct FatRegionEnv<'a> {
    pub(super) table: &'a mut BTreeMap<JsName, LinkItem>,
    pub(super) defined: &'a mut BTreeSet<JsName>,
    pub(super) live: &'a mut BTreeSet<JsName>,
    pub(super) names: &'a mut Vec<JsName>,
    pub(super) items: &'a mut ItemIndex,
    pub(super) vtables: &'a VtableIndex,
    pub(super) byte_views: ByteViewPlan,
    pub(super) heap: &'a mut HeapPlan,
    pub(super) fat_str: bool,
    pub(super) opts: &'a Opts,
}

/// Payload installed alongside a cloned [`LinkItem`].
enum ClonePayload {
    /// A cloned JIR-R [`Func`] whose `item` is rewritten to the synthetic `ItemId`.
    Func(Func),
    /// A synthesized JS [`NativeBody`] (clears `entry.standard` and excludes from flat ABI).
    Native(NativeBody),
}

/// Allocates collision-free synthetic clone/adapter names and [`ItemId`]s and registers cloned
/// [`LinkItem`]s into `table`, `items`, `funcs`/`repr_bodies`, and [`InstalledFatRegion`].
struct CloneInstaller<'a> {
    table: &'a mut BTreeMap<JsName, LinkItem>,
    defined: &'a BTreeSet<JsName>,
    items: &'a mut ItemIndex,
    installed: &'a mut InstalledFatRegion,
    next_hash: u64,
}

impl<'a> CloneInstaller<'a> {
    fn new(
        table: &'a mut BTreeMap<JsName, LinkItem>,
        defined: &'a BTreeSet<JsName>,
        items: &'a mut ItemIndex,
        installed: &'a mut InstalledFatRegion,
    ) -> Self {
        Self {
            table,
            defined,
            items,
            installed,
            next_hash: 1,
        }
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
    /// registering its `LinkItem`, `ItemIndex` entry, `Func`/`NativeBody`, and `fat_call_retargets`.
    fn install_synthetic_clone(
        &mut self,
        orig_name: &JsName,
        orig_id: Option<ItemId>,
        suffix: &str,
        payload: ClonePayload,
        funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
        repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    ) -> Option<(JsName, ItemId)> {
        let orig_item = self.table.get(orig_name)?.clone();
        let clone_name = self.fresh_name(orig_name, suffix);
        let synth_id = self.fresh_item_id();

        let mut cloned_item = crate::plan::native_types::clone_link_item(orig_item, &clone_name);
        if let Some(body) = cloned_item.jir.body.as_mut() {
            body.item = synth_id;
        }
        if let Some(summary) = cloned_item.jir.summary.as_mut() {
            summary.key.item = Some(synth_id);
        }

        let is_native = matches!(payload, ClonePayload::Native(_));
        if let Some(oid) = orig_id {
            if let Some(mut entry) = self.items.get(&oid).cloned() {
                entry.name = clone_name.as_str().to_owned();
                if is_native {
                    entry.standard = None;
                }
                self.items.insert(synth_id, entry);
                self.installed.added_item_ids.push(synth_id);
            }
        }

        self.table.insert(clone_name.clone(), cloned_item);
        match payload {
            ClonePayload::Func(mut cloned_func) => {
                cloned_func.item = synth_id;
                funcs.insert(clone_name.clone(), Ok(cloned_func));
            }
            ClonePayload::Native(native_body) => {
                repr_bodies.insert(clone_name.clone(), native_body);
                self.installed.abi_excluded_ids.insert(synth_id);
            }
        }

        self.installed.fat_items.insert(clone_name.clone());
        self.installed.added_items.insert(clone_name.clone());
        self.installed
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
        let Some(entry_item) = self.table.get(entry_name).cloned() else {
            return;
        };
        let adapter_name = self.fresh_name(entry_name, "b2f");
        let adapter_item = crate::plan::native_types::clone_link_item(entry_item, &adapter_name);
        self.table.insert(adapter_name.clone(), adapter_item);
        repr_bodies.insert(adapter_name.clone(), adapter_body);
        self.installed.fat_items.insert(adapter_name.clone());
        self.installed.added_items.insert(adapter_name.clone());
        self.installed
            .bstr_call_retargets
            .insert(entry_id, adapter_name);
        self.installed.abi_excluded_ids.insert(entry_id);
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
fn retarget_fat_item_calls(
    fat_items: &BTreeSet<JsName>,
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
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
        for block in &mut func.blocks {
            for op in block.all_ops_mut() {
                match &mut op.kind {
                    OpKind::Call {
                        callee: Callee::Direct { item, link_name },
                        ..
                    } => {
                        if let Some(&clone_id) = id_retargets.get(item) {
                            *item = clone_id;
                        } else if let Some(target_str) = interns.str(*link_name) {
                            if let Some(&clone_id) = name_retargets.get(target_str) {
                                *item = clone_id;
                            }
                        }
                    }
                    OpKind::Drop {
                        glue: DropGlue::Direct { item, link_name },
                        ..
                    } if include_drops => {
                        if let Some(&clone_id) = id_retargets.get(item) {
                            *item = clone_id;
                        } else if let Some(target_str) = interns.str(*link_name) {
                            if let Some(&clone_id) = name_retargets.get(target_str) {
                                *item = clone_id;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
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
    if let Some(body) = vt_item.jir.body.as_mut() {
        if let BodyKind::Vtable { entries, .. } = &mut body.kind {
            for entry in entries {
                match entry {
                    VtableEntry::Method(d) | VtableEntry::Drop(Some(d)) => {
                        if let Some(mname) = new_interns.str(d.link_name).map(str::to_owned) {
                            let key = JsName::new(mname);
                            if let Some((clone_n, clone_id)) = clone_name_map.get(&key) {
                                d.item = *clone_id;
                                d.link_name = new_interns.intern_str(clone_n.as_str());
                                changed = true;
                            }
                        }
                    }
                    VtableEntry::TraitVPtr(sv) => {
                        if let Some(sname) = new_interns.str(*sv).map(str::to_owned) {
                            let key = JsName::new(sname);
                            if let Some(clone_sv) = vtable_clone_names.get(&key) {
                                *sv = new_interns.intern_str(clone_sv.as_str());
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    if changed {
        vt_item.jir.use_shared_interns(Arc::new(new_interns));
    }
}

/// Installs region-scoped `$fstr` clones, vtables, `$f2b`/`$b2f` boundary adapters, fast
/// `Uint8Array` `core::str` `NativeBody`s, and `&str`-crossing `NativeString` bridges.
pub(super) fn install_fat_region_and_bodies(
    env: &mut FatRegionEnv<'_>,
    funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    region_plan: &FatStrRegion,
    mut table_undo: Option<&mut TableUndoLog>,
) -> (InstalledFatRegion, FatStrOptCtx) {
    if !env.fat_str
        || !env.opts.is_optimized()
        || !crate::lower::bstr::enabled_for(env.opts)
        || crate::lower::js::pass_disabled("bstr_opt")
    {
        return (InstalledFatRegion::default(), FatStrOptCtx::default());
    }

    let mut installed = InstalledFatRegion::default();
    let mut opt_ctx = FatStrOptCtx::default();
    let offered_set: BTreeSet<JsName> = env.names.iter().cloned().collect();

    {
        let mut installer = CloneInstaller::new(env.table, env.defined, env.items, &mut installed);

        // 0. If region-scoped `fat_str` is enabled, install `$fstr` clones for shared downward
        //    callees, clone shared `&str`-carrying vtables, install `$f2b`/`$b2f` adapters, and
        //    retarget `R` calls/drops to the `$fstr` clones.
        if region_plan.enabled {
            install_region_partition(
                &mut installer,
                env.vtables,
                funcs,
                repr_bodies,
                region_plan,
                &mut opt_ctx,
                &mut table_undo,
            );
        }

        // 1. Align `NativeMap` `KeyLowering::FatStrRef` lookups with `{ s: byteString, cap }`
        //    `NativeString` keys so non-ASCII keys match identically.
        if env.heap.native_string_enabled {
            for body in repr_bodies.values_mut() {
                crate::lower::bstr::rewrite_bytes_str_to_bstr_of(&mut body.statements);
            }
        }

        // 1b. Record authenticated `core::char::encode_utf8_raw*` names (and `$fstr` clones)
        //     for constant-char `starts_with`/`ends_with`/`eq` folding inside `fat_str` items.
        record_encode_utf8_names(installer.items, &mut opt_ctx);

        // Helper maps for region-scoped mode: retarget `R` calls to dedicated `$fstr` `NativeBody`
        // clones so `!R` callers never invoke fat-slice bodies.
        let mut std_retargets = FatStdRetargets::default();

        // 2. Install fast `Uint8Array` fat-slice `NativeBody`s for all live `is_fast_str_op()`
        //    items when Tier A typed heap is active and raw byte views are absent.
        let fast_direct_bytes = env.heap.typed_heap_enabled
            && !env.heap.non_rc_raw_alloc_reachable
            && !env.byte_views.raw_byte_derefs;
        opt_ctx.fast_direct_bytes = fast_direct_bytes;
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
        if installer.installed.enabled {
            retarget_fat_item_calls(
                &installer.installed.fat_items,
                installer.table,
                funcs,
                repr_bodies,
                &std_retargets.by_id,
                &std_retargets.by_name,
                false,
            );
        }
    }

    // Register all added region items (`$fstr` clones, vtables, `$b2f` adapters, bridges).
    if !installed.added_items.is_empty() {
        for added in &installed.added_items {
            env.names.push(added.clone());
            env.defined.insert(added.clone());
            env.live.insert(added.clone());
        }
        env.names.sort();
        env.names.dedup();
    }

    (installed, opt_ctx)
}

fn install_region_partition(
    installer: &mut CloneInstaller<'_>,
    default_vtables: &VtableIndex,
    funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    region_plan: &FatStrRegion,
    opt_ctx: &mut FatStrOptCtx,
    table_undo: &mut Option<&mut TableUndoLog>,
) {
    installer.installed.enabled = true;
    installer
        .installed
        .fat_items
        .extend(region_plan.fat_only.iter().cloned());
    installer
        .installed
        .fat_items
        .extend(region_plan.fat_statics.iter().cloned());
    installer
        .installed
        .fat_items
        .extend(region_plan.fat_only_vtables.iter().cloned());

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
                log.record_body(vt_name, vt_item.jir.body.clone());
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
                if let Some(BodyKind::Vtable {
                    concrete,
                    trait_ref,
                    ..
                }) = cloned_vt.jir.body.as_ref().map(|b| &b.kind)
                {
                    fat_vt_idx.insert((*concrete, *trait_ref), clone_vt.as_str().to_owned());
                }
                installer.table.insert(clone_vt.clone(), cloned_vt);
                installer.installed.fat_items.insert(clone_vt.clone());
                installer.installed.added_items.insert(clone_vt.clone());
            }
        }
        installer.installed.fat_vtables = Some(fat_vt_idx);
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
            installer.installed.abi_excluded_ids.insert(exit_id);
            orig_id_to_clone.insert(exit_id, synth_id);
            orig_name_to_clone.insert(exit_name.clone(), synth_id);
        }
    }

    // Retarget direct calls and drops inside all `fat_items` functions from `orig_id`
    // (or `orig_name`) -> `clone_id` so `fat_items` exclusively call `$fstr` clones and
    // `$f2b` exit adapters.
    retarget_fat_item_calls(
        &installer.installed.fat_items,
        installer.table,
        funcs,
        repr_bodies,
        &orig_id_to_clone,
        &orig_name_to_clone,
        true,
    );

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
            opt_ctx.encode_utf8.insert(entry.name.clone());
            if let Some(cloned) = opt_ctx.vtable_remaps.get(&entry.name).cloned() {
                opt_ctx.encode_utf8.insert(cloned);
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

fn install_fast_str_op_bodies(
    installer: &mut CloneInstaller<'_>,
    live: &BTreeSet<JsName>,
    offered_set: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    opt_ctx: &mut FatStrOptCtx,
    retargets: &mut FatStdRetargets,
) {
    let mut fast_ops = Vec::new();
    for (name, item) in installer.table.iter() {
        if !live.contains(name) || !offered_set.contains(name) || repr_bodies.contains_key(name) {
            continue;
        }
        let Some(body) = item.jir.body.as_ref() else {
            continue;
        };
        let BodySemantic::Standard(op) = body.semantic else {
            continue;
        };
        if !op.is_fast_str_op() {
            continue;
        }
        if let Some((native_body, cmp_variants)) = build_fat_str_fast_op_body(op, item, body) {
            fast_ops.push((name.clone(), body.item, op, native_body, cmp_variants));
        }
    }

    for (name, orig_id, op, native_body, cmp_variants) in fast_ops {
        let installed_name = if installer.installed.enabled {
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
                opt_ctx.str_eq.insert(installed_name.as_str().to_owned());
            }
            StandardOperation::BstrCmp => {
                if let Some(variants) = cmp_variants {
                    opt_ctx
                        .str_cmp
                        .insert(installed_name.as_str().to_owned(), variants);
                }
            }
            StandardOperation::BstrStartsWith => {
                opt_ctx
                    .str_starts_with
                    .insert(installed_name.as_str().to_owned());
            }
            StandardOperation::BstrEndsWith => {
                opt_ctx
                    .str_ends_with
                    .insert(installed_name.as_str().to_owned());
            }
            _ => {}
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "installs bridged NativeString bodies and updates heap + region retarget maps"
)]
fn install_nstr_bridges(
    installer: &mut CloneInstaller<'_>,
    live: &BTreeSet<JsName>,
    offered_set: &BTreeSet<JsName>,
    heap: &mut HeapPlan,
    funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
    repr_bodies: &mut BTreeMap<JsName, NativeBody>,
    opt_ctx: &mut FatStrOptCtx,
    retargets: &mut FatStdRetargets,
) {
    let mut bridge_targets: BTreeMap<JsName, StandardOperation> = BTreeMap::new();
    let mut unbridgeable = false;
    if !installer.installed.enabled {
        for (name, item) in installer.table.iter() {
            if !live.contains(name) || !offered_set.contains(name) {
                continue;
            }
            if let Some(BodySemantic::Standard(op)) = item.jir.body.as_ref().map(|b| b.semantic) {
                if is_fat_str_bridged_nstr_op(op) {
                    bridge_targets.insert(name.clone(), op);
                }
            }
        }
    }
    for (fname, entry) in funcs.iter() {
        if repr_bodies.contains_key(fname)
            || (installer.installed.enabled && !installer.installed.fat_items.contains(fname))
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
                    let Callee::Direct { link_name, .. } = callee else {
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
        let installed_name = if installer.installed.enabled {
            let orig_id = installer
                .table
                .get(&target_name)
                .and_then(|item| item.jir.body.as_ref())
                .map(|b| b.item);
            let Some((clone_name, synth_id)) = installer.install_synthetic_clone(
                &target_name,
                orig_id,
                "fstr",
                ClonePayload::Native(build_fat_str_nstr_bridge_body(op)),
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
                repr_bodies.insert(target_name.clone(), build_fat_str_nstr_bridge_body(op));
            }
            target_name
        };
        match op {
            StandardOperation::NativeStrAsStr | StandardOperation::StringAsStr => {
                opt_ctx
                    .nstr_as_str
                    .insert(installed_name.as_str().to_owned());
            }
            StandardOperation::NativeStrFromStr => {
                opt_ctx
                    .nstr_from_str
                    .insert(installed_name.as_str().to_owned());
            }
            StandardOperation::NativeStrPushStr => {
                opt_ctx
                    .nstr_push_str
                    .insert(installed_name.as_str().to_owned());
            }
            _ => {}
        }
    }

    for (fname, entry) in funcs.iter_mut() {
        if repr_bodies.contains_key(fname)
            || (installer.installed.enabled && !installer.installed.fat_items.contains(fname))
        {
            continue;
        }
        let Ok(func) = entry else { continue };
        for block in &mut func.blocks {
            for op in block.all_ops_mut() {
                if let OpKind::Call { semantic, .. } = &mut op.kind {
                    if matches!(
                        semantic,
                        CallSemantic::Standard(std_op) if is_fat_str_bridged_nstr_op(*std_op)
                    ) {
                        *semantic = CallSemantic::Ordinary;
                    }
                }
            }
        }
    }
}
