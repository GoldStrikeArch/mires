//! Per-function scan summaries and per-`Interns` type metadata for `opt::post_dce`.
//!
//! Consolidates the read-only IR inspections of all six post-DCE sub-passes (`post_o_ir_live`,
//! `panic_info`, `caller_loc`, `two_way_searcher`, `f64_display`, `const_params`) into a single
//! per-function [`CachedPostDceFnScan`] that can be extracted in parallel on cold builds and
//! reused from [`PhaseCAnalysesMemCache`] on warm daemon builds.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use mires_jir_ssa::repr::{Func, OpKind, RCallee, RTerm, Root, VerifiedFunc};
use mires_object::jir::hash::{Hash128, Hasher128};
use mires_object::jir::origin::CallerLocation;
use mires_object::jir::semantic::{
    CallSemantic, CastKind, DefinitionId, DropGlue, ItemId, StandardOperation,
};
use mires_object::jir::types::{IntWidth, TypeId, TypeKind};
use mires_object::object::ItemKind;

use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::repr::AbiRewritten;
use crate::jir::Interns;
use crate::plan::flat_common::{
    expand_post_o_func_refs, is_replaced_boundary_stub, PostOFuncRefPolicy,
};
use crate::ptr_key::InternsKey;

use super::caller_loc::{
    assert_lang_fn_name, collect_const_tree_fn_items, func_last_param_is_unused,
};
use super::const_params::collect_ty_callable_items_and_defs;
use super::f64_display::{build_func_def_info, func_const_scalar_u128, has_f64_display_fmt_sig};
use super::panic_info::find_panic_info_types;
use super::two_way_searcher::find_two_way_searcher_types;
use super::{proj_path_reads_target_field, type_matches_or_ptr};

/// Per-`Interns` memoized `PanicInfo` / `TwoWaySearcher` descriptor tables (computed once per
/// unique CGU `Interns` instead of once per function).
pub(super) struct InternsPostDceMeta {
    pub(super) pi_tys: BTreeMap<TypeId, (u32, TypeId)>,
    pub(super) pi_set: BTreeSet<TypeId>,
    pub(super) pi_fields: BTreeMap<TypeId, BTreeSet<u32>>,
    pub(super) tw_tys: BTreeMap<TypeId, BTreeSet<u32>>,
    pub(super) tw_set: BTreeSet<TypeId>,
    pub(super) tw_fields: BTreeMap<TypeId, BTreeSet<u32>>,
}

impl InternsPostDceMeta {
    pub(super) fn build(interns: &Interns) -> Self {
        let types = &interns.types;
        let pi_tys = find_panic_info_types(interns);
        let pi_set: BTreeSet<TypeId> = pi_tys.keys().map(|&t| types.peeled(t)).collect();
        let pi_fields: BTreeMap<TypeId, BTreeSet<u32>> = pi_tys
            .iter()
            .map(|(&t, &(f, _))| (types.peeled(t), BTreeSet::from([f])))
            .collect();
        let tw_tys = find_two_way_searcher_types(interns);
        let tw_set: BTreeSet<TypeId> = tw_tys.keys().map(|&t| types.peeled(t)).collect();
        let tw_fields: BTreeMap<TypeId, BTreeSet<u32>> = tw_tys
            .iter()
            .map(|(&t, fs)| (types.peeled(t), fs.clone()))
            .collect();
        Self {
            pi_tys,
            pi_set,
            pi_fields,
            tw_tys,
            tw_set,
            tw_fields,
        }
    }
}

pub(super) struct InternsMetaMap<'a> {
    map: HashMap<InternsKey<'a>, InternsPostDceMeta>,
}

impl<'a> InternsMetaMap<'a> {
    pub(super) fn build(table: &'a BTreeMap<JsName, LinkItem>, live: &BTreeSet<JsName>) -> Self {
        let mut unique: Vec<&'a Interns> = Vec::new();
        let mut seen: BTreeSet<InternsKey<'a>> = BTreeSet::new();
        for name in live {
            if let Some(interns) = table.get(name).and_then(|it| it.jir.interns()) {
                if seen.insert(InternsKey::of(interns)) {
                    unique.push(interns);
                }
            }
        }
        let entries: Vec<(InternsKey<'a>, InternsPostDceMeta)> =
            if unique.len() > 4 && crate::par::num_threads() > 1 {
                crate::par::map(&unique, |&interns| {
                    (InternsKey::of(interns), InternsPostDceMeta::build(interns))
                })
            } else {
                unique
                    .iter()
                    .map(|&interns| (InternsKey::of(interns), InternsPostDceMeta::build(interns)))
                    .collect()
            };
        Self {
            map: entries.into_iter().collect(),
        }
    }

    pub(super) fn get(&self, interns: &'a Interns) -> Option<&InternsPostDceMeta> {
        self.map.get(&InternsKey::of(interns))
    }
}

#[derive(Clone, Debug)]
pub(super) struct ConstParamDirectCall {
    pub(super) callee: ItemId,
    pub(super) link_name: Option<JsName>,
    pub(super) arg_consts: Vec<Option<(u128, IntWidth)>>,
}

pub(super) type VtableRefMap<'a> =
    BTreeMap<(TypeId, Option<mires_object::jir::semantic::TraitRefKey>), &'a JsName>;
pub(super) type VtableWithDigest<'a> = (&'a VtableRefMap<'a>, Hash128);

/// Bit-packed boolean flags for [`CachedPostDceFnScan`] (replaces 11 separate `bool` fields).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct PostDceScanFlags(u16);

impl PostDceScanFlags {
    pub(super) const POST_O_REPLACED_STUB: u16 = 1 << 0;
    pub(super) const PI_SIG_USES_PI: u16 = 1 << 1;
    pub(super) const PI_ABORTS_UNCONDITIONALLY: u16 = 1 << 2;
    pub(super) const PI_CALL_OTHER_ABORTS: u16 = 1 << 3;
    pub(super) const PI_WRITES_LOC: u16 = 1 << 4;
    pub(super) const LAST_PARAM_UNUSED: u16 = 1 << 5;
    pub(super) const USES_CALLER_LOC_INTRINSIC: u16 = 1 << 6;
    pub(super) const OTHER_LOC_FORWARD_PINS_SELF: u16 = 1 << 7;
    pub(super) const TW_SIG_USES_TW: u16 = 1 << 8;
    pub(super) const TW_ABORTS_UNCONDITIONALLY: u16 = 1 << 9;
    pub(super) const IS_F64_DISPLAY_SIG: u16 = 1 << 10;
    pub(super) const POST_O_HAS_PTR_COERCION: u16 = 1 << 11;

    #[inline]
    pub(super) const fn bits(self) -> u16 {
        self.0
    }

    #[inline]
    pub(super) fn set_if(&mut self, bit: u16, cond: bool) {
        if cond {
            self.0 |= bit;
        }
    }

    #[inline]
    pub(super) const fn has(self, bit: u16) -> bool {
        (self.0 & bit) != 0
    }
}

/// Consolidated per-function local scan facts for all six `opt::post_dce` sub-passes.
#[derive(Clone, Debug)]
pub(crate) struct CachedPostDceFnScan {
    pub(super) flags: PostDceScanFlags,

    // 0. Post-O IR reachability edges
    pub(super) post_o_edges: Vec<JsName>,
    pub(super) post_o_vtable_digest: Option<Hash128>,
    pub(super) post_o_item_deps_digest: Option<Hash128>,

    // 1. PanicInfo.location dead-store analysis
    pub(super) pi_call_direct_link_names: Vec<JsName>,
    pub(super) pi_call_foreign_symbols: Vec<JsName>,

    // 2. CallerLocation stripping + shared non-intercepted fn refs
    pub(super) const_fn_items: Vec<ItemId>,
    pub(super) cast_fn_def_items: Vec<ItemId>,
    pub(super) intrinsic_fallback_items: Vec<ItemId>,
    pub(super) direct_loc_forward_callees: Vec<ItemId>,
    pub(super) assert_loc_lang_fns: Vec<&'static str>,
    pub(super) tracked_direct_call_callees: Vec<ItemId>,

    // 3. TwoWaySearcher::new simplification
    pub(super) tw_dce_would_change: Option<bool>,
    pub(super) tw_call_direct_link_names: Vec<JsName>,

    // 4. Unpadded f64 Display lowering
    pub(super) direct_callee_items: Vec<ItemId>,

    // 5. Uniform const scalar param propagation
    pub(super) host_marker_calls: Vec<(ItemId, Option<JsName>)>,
    pub(super) const_param_excluded_items: Vec<ItemId>,
    pub(super) const_param_excluded_names: Vec<JsName>,
    pub(super) const_param_excluded_defs: Vec<DefinitionId>,
    pub(super) const_param_direct_calls: Vec<ConstParamDirectCall>,

    /// Deterministic content digest over every field of this scan plus function signature/item
    /// shape and `InternsPostDceMeta` presence flags, powering O(|changed_fns|) Layer-1
    /// [`super::PostDceSnapshot`] reuse.
    pub(super) scan_content_hash: Hash128,
}

impl CachedPostDceFnScan {
    pub(crate) fn estimate_bytes(&self) -> usize {
        let mut total = std::mem::size_of::<Self>()
            .saturating_add(self.const_fn_items.len().saturating_mul(32))
            .saturating_add(self.cast_fn_def_items.len().saturating_mul(32))
            .saturating_add(self.intrinsic_fallback_items.len().saturating_mul(32))
            .saturating_add(self.direct_loc_forward_callees.len().saturating_mul(32))
            .saturating_add(self.assert_loc_lang_fns.len().saturating_mul(16))
            .saturating_add(self.tracked_direct_call_callees.len().saturating_mul(32))
            .saturating_add(self.direct_callee_items.len().saturating_mul(32))
            .saturating_add(self.const_param_excluded_items.len().saturating_mul(32))
            .saturating_add(self.const_param_excluded_defs.len().saturating_mul(16));
        for n in self
            .post_o_edges
            .iter()
            .chain(self.pi_call_direct_link_names.iter())
            .chain(self.pi_call_foreign_symbols.iter())
            .chain(self.tw_call_direct_link_names.iter())
            .chain(self.const_param_excluded_names.iter())
        {
            total = total.saturating_add(n.as_str().len() + std::mem::size_of::<JsName>());
        }
        for (_, opt_n) in &self.host_marker_calls {
            total = total
                .saturating_add(48)
                .saturating_add(opt_n.as_ref().map_or(0, |n| n.as_str().len()));
        }
        for call in &self.const_param_direct_calls {
            total = total
                .saturating_add(std::mem::size_of::<ConstParamDirectCall>())
                .saturating_add(call.arg_consts.len().saturating_mul(24))
                .saturating_add(call.link_name.as_ref().map_or(0, |n| n.as_str().len()));
        }
        total.max(64)
    }
}

pub(super) fn compute_vtable_map_digest(vtables: &VtableRefMap<'_>) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.post_dce.vtable_map.v1\0");
    h.write(&(vtables.len() as u64).to_le_bytes());
    for ((ty, def), name) in vtables {
        h.write(&ty.0.to_le_bytes());
        match def {
            Some(key) => {
                h.write(&[1]);
                h.write(&key.def.crate_id.to_le_bytes());
                h.write(&key.def.local_hash.to_le_bytes());
                h.write(&key.args_hash.to_le_bytes());
            }
            None => h.write(&[0]),
        }
        h.write(&(name.as_str().len() as u64).to_le_bytes());
        h.write(name.as_str().as_bytes());
    }
    h.finish()
}

pub(super) fn hash_item_refs_and_deps(item: &LinkItem) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.post_dce.item_deps.v1\0");
    h.write(&(item.refs.len() as u64).to_le_bytes());
    for r in &item.refs {
        h.write(&(r.as_str().len() as u64).to_le_bytes());
        h.write(r.as_str().as_bytes());
    }
    if let Some(summary) = item.jir.summary() {
        h.write(&[1]);
        h.write(&(summary.deps.len() as u64).to_le_bytes());
        for d in &summary.deps {
            h.write(&(d.as_str().len() as u64).to_le_bytes());
            h.write(d.as_str().as_bytes());
        }
    } else {
        h.write(&[0]);
    }
    h.finish()
}

pub(super) fn func_has_ptr_coercion(func: &Func) -> bool {
    func.blocks.iter().any(|b| {
        b.all_ops().any(|op| {
            matches!(
                op.kind,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    ..
                }
            )
        })
    })
}

pub(super) fn post_dce_local_cache_key(fn_digest: Hash128, mode_bits: u8) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.phase_c.post_dce_local.v2\0");
    h.write(&crate::link::partition::cache::exe_fingerprint().to_bytes());
    h.write(&fn_digest.to_bytes());
    h.write(&[mode_bits]);
    h.finish()
}

fn hash_scan_str_lp(h: &mut Hasher128, s: &str) {
    h.write(&(s.len() as u64).to_le_bytes());
    h.write(s.as_bytes());
}

fn hash_scan_item_id(h: &mut Hasher128, id: ItemId) {
    h.write(&id.definition.crate_id.to_le_bytes());
    h.write(&id.definition.local_hash.to_le_bytes());
    h.write(&id.instantiation.to_le_bytes());
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes exhaustive content digest of CachedPostDceFnScan for PostDceSnapshot validation"
)]
fn compute_scan_content_hash(
    func: &Func,
    meta: &InternsPostDceMeta,
    flags: PostDceScanFlags,
    post_o_edges: &[JsName],
    pi_call_direct_link_names: &[JsName],
    pi_call_foreign_symbols: &[JsName],
    const_fn_items: &[ItemId],
    cast_fn_def_items: &[ItemId],
    intrinsic_fallback_items: &[ItemId],
    direct_loc_forward_callees: &[ItemId],
    assert_loc_lang_fns: &[&'static str],
    tracked_direct_call_callees: &[ItemId],
    tw_dce_would_change: Option<bool>,
    tw_call_direct_link_names: &[JsName],
    direct_callee_items: &[ItemId],
    host_marker_calls: &[(ItemId, Option<JsName>)],
    const_param_excluded_items: &[ItemId],
    const_param_excluded_names: &[JsName],
    const_param_excluded_defs: &[DefinitionId],
    const_param_direct_calls: &[ConstParamDirectCall],
) -> Hash128 {
    let mut h = Hasher128::new();
    h.write(b"mires.phase_c.post_dce_scan_content.v1\0");
    hash_scan_item_id(&mut h, func.item);
    h.write(&[
        u8::from(func.sig.abi.caller_location),
        u8::from(func.sig.abi.spread.is_some()),
        u8::from(!meta.pi_tys.is_empty()),
        u8::from(!meta.tw_tys.is_empty()),
        match tw_dce_would_change {
            None => 0u8,
            Some(false) => 1,
            Some(true) => 2,
        },
    ]);
    h.write(&flags.bits().to_le_bytes());
    h.write(&func.sig.abi.parameters.to_le_bytes());
    h.write(&(func.sig.arguments.len() as u64).to_le_bytes());
    for &arg_ty in &func.sig.arguments {
        h.write(&arg_ty.0.to_le_bytes());
    }
    h.write(&func.sig.result.0.to_le_bytes());
    h.write(&(func.params().len() as u64).to_le_bytes());
    for &pv in func.params() {
        h.write(&func.values[pv].ty.0.to_le_bytes());
        h.write(&[func.values[pv].carrier as u8]);
    }
    let hash_names = |h: &mut Hasher128, names: &[JsName]| {
        h.write(&(names.len() as u64).to_le_bytes());
        for n in names {
            hash_scan_str_lp(h, n.as_str());
        }
    };
    let hash_items = |h: &mut Hasher128, ids: &[ItemId]| {
        h.write(&(ids.len() as u64).to_le_bytes());
        for &id in ids {
            hash_scan_item_id(h, id);
        }
    };
    hash_names(&mut h, post_o_edges);
    hash_names(&mut h, pi_call_direct_link_names);
    hash_names(&mut h, pi_call_foreign_symbols);
    hash_items(&mut h, const_fn_items);
    hash_items(&mut h, cast_fn_def_items);
    hash_items(&mut h, intrinsic_fallback_items);
    hash_items(&mut h, direct_loc_forward_callees);
    h.write(&(assert_loc_lang_fns.len() as u64).to_le_bytes());
    for &lf in assert_loc_lang_fns {
        hash_scan_str_lp(&mut h, lf);
    }
    hash_items(&mut h, tracked_direct_call_callees);
    hash_names(&mut h, tw_call_direct_link_names);
    hash_items(&mut h, direct_callee_items);
    h.write(&(host_marker_calls.len() as u64).to_le_bytes());
    for (id, name) in host_marker_calls {
        hash_scan_item_id(&mut h, *id);
        match name {
            Some(n) => {
                h.write(&[1]);
                hash_scan_str_lp(&mut h, n.as_str());
            }
            None => h.write(&[0]),
        }
    }
    hash_items(&mut h, const_param_excluded_items);
    hash_names(&mut h, const_param_excluded_names);
    h.write(&(const_param_excluded_defs.len() as u64).to_le_bytes());
    for d in const_param_excluded_defs {
        h.write(&d.crate_id.to_le_bytes());
        h.write(&d.local_hash.to_le_bytes());
    }
    h.write(&(const_param_direct_calls.len() as u64).to_le_bytes());
    for call in const_param_direct_calls {
        hash_scan_item_id(&mut h, call.callee);
        match &call.link_name {
            Some(n) => {
                h.write(&[1]);
                hash_scan_str_lp(&mut h, n.as_str());
            }
            None => h.write(&[0]),
        }
        h.write(&(call.arg_consts.len() as u64).to_le_bytes());
        for c in &call.arg_consts {
            match c {
                Some((bits, width)) => {
                    h.write(&[1, *width as u8]);
                    h.write(&bits.to_le_bytes());
                }
                None => h.write(&[0]),
            }
        }
    }
    h.finish()
}

pub(super) struct ExtractPostDceOpts<'a> {
    pub(super) vtables: Option<VtableWithDigest<'a>>,
    pub(super) check_tw_dce: bool,
}

/// Extracts all read-only per-function `post_dce` scan facts in one pass over `(vf, interns)`.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass extractor consolidating all 6 post_dce sub-pass IR scans"
)]
pub(super) fn extract_post_dce_fn_scan(
    item: &LinkItem,
    vf: &VerifiedFunc<AbiRewritten>,
    interns: &Interns,
    meta: &InternsPostDceMeta,
    opts: ExtractPostDceOpts<'_>,
) -> CachedPostDceFnScan {
    let func: &Func = vf.as_func();
    let types = &interns.types;
    let has_pi = !meta.pi_tys.is_empty();
    let has_tw = !meta.tw_tys.is_empty();
    let caller_tracks = func.sig.abi.caller_location;
    let replaced_stub = is_replaced_boundary_stub(item);

    // 0. Post-O reachability edges (when requested and not a replaced boundary stub).
    let mut post_o_edges: Vec<JsName> = Vec::new();
    let mut has_ptr_coercion = false;
    let mut post_o_uses_item_deps = false;
    if let Some((vtables, _)) = opts.vtables {
        if item.kind == ItemKind::Fn && !replaced_stub {
            let mut edge_set: BTreeSet<JsName> = BTreeSet::new();
            expand_post_o_func_refs(
                item,
                func,
                interns,
                vtables,
                PostOFuncRefPolicy::Full,
                &mut |s| {
                    edge_set.insert(JsName::new(s.to_owned()));
                },
            );
            post_o_edges = edge_set.into_iter().collect();
        }
    }

    // 1. PanicInfo / TwoWaySearcher signature flags + f64 Display signature flag.
    let pi_sig_uses_pi = has_pi
        && (func
            .sig
            .arguments
            .iter()
            .any(|&t| type_matches_or_ptr(types, t, &meta.pi_set))
            || type_matches_or_ptr(types, func.sig.result, &meta.pi_set));
    let tw_sig_uses_tw = has_tw
        && (func
            .sig
            .arguments
            .iter()
            .any(|&t| type_matches_or_ptr(types, t, &meta.tw_set))
            || type_matches_or_ptr(types, func.sig.result, &meta.tw_set));
    let is_f64_display_sig = has_f64_display_fmt_sig(func, interns);
    let last_param_unused = caller_tracks && func_last_param_is_unused(func);

    // Check if `func` has any non-marker direct call with args so `build_func_def_info` is
    // skipped for leaf/no-arg functions.
    let mut needs_def_info = false;
    for block in &func.blocks {
        for op in block.all_ops() {
            if let OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                args,
                semantic,
                ..
            } = &op.kind
            {
                if !args.is_empty()
                    && semantic.host_payload().is_none()
                    && !matches!(
                        semantic,
                        CallSemantic::Standard(
                            StandardOperation::SliceSort | StandardOperation::SliceSortCmp
                        )
                    )
                    && !interns
                        .str(*link_name)
                        .is_some_and(crate::lower::js::host::is_marker_name)
                {
                    needs_def_info = true;
                    break;
                }
            }
        }
        if needs_def_info {
            break;
        }
    }
    let def_info = needs_def_info.then(|| build_func_def_info(func));

    let mut pi_aborts_unconditionally = false;
    let mut pi_call_direct_link_names: BTreeSet<JsName> = BTreeSet::new();
    let mut pi_call_foreign_symbols: BTreeSet<JsName> = BTreeSet::new();
    let mut pi_call_other_aborts = false;
    let mut pi_writes_loc = false;

    let mut const_fn_items: BTreeSet<ItemId> = BTreeSet::new();
    let mut cast_fn_def_items: BTreeSet<ItemId> = BTreeSet::new();
    let mut intrinsic_fallback_items: BTreeSet<ItemId> = BTreeSet::new();
    let mut uses_caller_loc_intrinsic = false;
    let mut direct_loc_forward_callees: BTreeSet<ItemId> = BTreeSet::new();
    let mut other_loc_forward_pins_self = false;
    let mut assert_loc_lang_fns: BTreeSet<&'static str> = BTreeSet::new();
    let mut tracked_direct_call_callees: BTreeSet<ItemId> = BTreeSet::new();

    let mut tw_aborts_unconditionally = false;
    let mut tw_call_direct_link_names: BTreeSet<JsName> = BTreeSet::new();

    let mut direct_callee_items: BTreeSet<ItemId> = BTreeSet::new();

    let mut host_marker_calls: Vec<(ItemId, Option<JsName>)> = Vec::new();
    let mut const_param_excluded_items: BTreeSet<ItemId> = BTreeSet::new();
    let mut const_param_excluded_names: BTreeSet<JsName> = BTreeSet::new();
    let mut const_param_excluded_defs: BTreeSet<DefinitionId> = BTreeSet::new();
    let mut const_param_direct_calls: Vec<ConstParamDirectCall> = Vec::new();

    let record_val_callables =
        |args: &[mires_jir_ssa::repr::ValueId],
         result: Option<mires_jir_ssa::repr::ValueId>,
         out_items: &mut BTreeSet<ItemId>,
         out_defs: &mut BTreeSet<DefinitionId>| {
            for &arg in args {
                if let Some(ty) = func.ty(arg) {
                    collect_ty_callable_items_and_defs(types, ty, out_items, out_defs);
                }
            }
            if let Some(res) = result.and_then(|r| func.ty(r)) {
                collect_ty_callable_items_and_defs(types, res, out_items, out_defs);
            }
        };

    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Const(tree) => {
                    collect_const_tree_fn_items(tree, &mut const_fn_items);
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } => {
                    if has_pi || has_tw {
                        let peeled = types.peeled(func.values[*base].ty);
                        if has_pi && meta.pi_tys.get(&peeled).is_some_and(|&(f, _)| f == *field) {
                            pi_aborts_unconditionally = true;
                        }
                        if has_tw
                            && meta
                                .tw_fields
                                .get(&peeled)
                                .is_some_and(|fs| fs.contains(field))
                        {
                            tw_aborts_unconditionally = true;
                        }
                    }
                }
                OpKind::BorrowView {
                    root,
                    path,
                    mutable,
                } => {
                    if has_pi || has_tw {
                        let root_ty = match *root {
                            Root::Cell(c) => func.cells[c].ty,
                            Root::Value(v) => func.values[v].ty,
                        };
                        if has_pi {
                            if proj_path_reads_target_field(types, root_ty, path, &meta.pi_fields) {
                                pi_aborts_unconditionally = true;
                            }
                            if *mutable
                                && type_matches_or_ptr(types, root_ty, &meta.pi_set)
                                && path.is_empty()
                            {
                                pi_aborts_unconditionally = true;
                            }
                        }
                        if has_tw
                            && proj_path_reads_target_field(types, root_ty, path, &meta.tw_fields)
                        {
                            tw_aborts_unconditionally = true;
                        }
                    }
                }
                OpKind::RawView { root, .. } => {
                    if has_pi || has_tw {
                        let root_ty = match *root {
                            Root::Cell(c) => func.cells[c].ty,
                            Root::Value(v) => func.values[v].ty,
                        };
                        if has_pi && type_matches_or_ptr(types, root_ty, &meta.pi_set) {
                            pi_aborts_unconditionally = true;
                        }
                        if has_tw && type_matches_or_ptr(types, root_ty, &meta.tw_set) {
                            tw_aborts_unconditionally = true;
                        }
                    }
                }
                OpKind::Cast {
                    kind, v, from, to, ..
                } => {
                    if *kind == CastKind::PointerCoercion {
                        has_ptr_coercion = true;
                    }
                    if matches!(
                        types.get(types.peeled(*from)).map(|d| &d.kind),
                        Some(TypeKind::Closure {
                            fn_pointer_shim: None,
                            ..
                        })
                    ) {
                        post_o_uses_item_deps = true;
                    }
                    if matches!(kind, CastKind::PointerCoercion | CastKind::Transmute) {
                        if let Some(TypeKind::FnDef {
                            instance: Some(target),
                            ..
                        }) = types.get(types.peeled(*from)).map(|d| &d.kind)
                        {
                            cast_fn_def_items.insert(target.item);
                        }
                        collect_ty_callable_items_and_defs(
                            types,
                            *from,
                            &mut const_param_excluded_items,
                            &mut const_param_excluded_defs,
                        );
                    }
                    if !matches!(kind, CastKind::Subtype) {
                        if has_pi
                            && (type_matches_or_ptr(types, func.values[*v].ty, &meta.pi_set)
                                || type_matches_or_ptr(types, *from, &meta.pi_set)
                                || type_matches_or_ptr(types, *to, &meta.pi_set))
                        {
                            pi_aborts_unconditionally = true;
                        }
                        if has_tw
                            && (type_matches_or_ptr(types, func.values[*v].ty, &meta.tw_set)
                                || type_matches_or_ptr(types, *from, &meta.tw_set)
                                || type_matches_or_ptr(types, *to, &meta.tw_set))
                        {
                            tw_aborts_unconditionally = true;
                        }
                    }
                }
                OpKind::Intrinsic {
                    name: iname,
                    args,
                    fallback,
                    track_caller,
                    ..
                } => {
                    if let Some(fb) = fallback {
                        intrinsic_fallback_items.insert(fb.item);
                    }
                    if caller_tracks
                        && interns.str(*iname) == Some("caller_location")
                        && !matches!(track_caller, CallerLocation::Site(_))
                    {
                        uses_caller_loc_intrinsic = true;
                    }
                    if has_pi
                        && args
                            .iter()
                            .any(|&a| type_matches_or_ptr(types, func.values[a].ty, &meta.pi_set))
                    {
                        pi_aborts_unconditionally = true;
                    }
                    if has_tw
                        && args
                            .iter()
                            .any(|&a| type_matches_or_ptr(types, func.values[a].ty, &meta.tw_set))
                    {
                        tw_aborts_unconditionally = true;
                    }
                }
                OpKind::Host { payload, args, .. } => {
                    post_o_uses_item_deps = true;
                    for (_, helper) in payload.helpers() {
                        const_param_excluded_items.insert(helper.item);
                        if let Some(s) = interns.str(helper.link_name) {
                            const_param_excluded_names.insert(JsName::new(s.to_owned()));
                        }
                    }
                    record_val_callables(
                        args,
                        op.result,
                        &mut const_param_excluded_items,
                        &mut const_param_excluded_defs,
                    );
                    if has_pi
                        && args
                            .iter()
                            .any(|&a| type_matches_or_ptr(types, func.values[a].ty, &meta.pi_set))
                    {
                        pi_aborts_unconditionally = true;
                    }
                    if has_tw
                        && args
                            .iter()
                            .any(|&a| type_matches_or_ptr(types, func.values[a].ty, &meta.tw_set))
                    {
                        tw_aborts_unconditionally = true;
                    }
                }
                OpKind::Drop { root, glue, .. } => {
                    if let DropGlue::Direct(target) = glue {
                        const_param_excluded_items.insert(target.item);
                        if let Some(s) = interns.str(target.link_name) {
                            const_param_excluded_names.insert(JsName::new(s.to_owned()));
                        }
                    }
                    if has_pi && !matches!(glue, DropGlue::None) {
                        let root_ty = match *root {
                            Root::Cell(c) => func.cells[c].ty,
                            Root::Value(v) => func.values[v].ty,
                        };
                        if type_matches_or_ptr(types, root_ty, &meta.pi_set) {
                            pi_aborts_unconditionally = true;
                        }
                    }
                }
                OpKind::Aggregate {
                    variant,
                    fields,
                    active_field,
                    ..
                } => {
                    if has_pi {
                        let is_pi_ctor = *variant == 0
                            && active_field.is_none()
                            && op.result.is_some_and(|r| {
                                meta.pi_set.contains(&types.peeled(func.values[r].ty))
                            });
                        if is_pi_ctor {
                            pi_writes_loc = true;
                        } else if fields
                            .iter()
                            .any(|&f| type_matches_or_ptr(types, func.values[f].ty, &meta.pi_set))
                        {
                            pi_aborts_unconditionally = true;
                        }
                    }
                }
                OpKind::Repeat { v, .. } | OpKind::StoreThrough { v, .. } => {
                    if has_pi && type_matches_or_ptr(types, func.values[*v].ty, &meta.pi_set) {
                        pi_aborts_unconditionally = true;
                    }
                }
                OpKind::SetField {
                    base,
                    variant,
                    field,
                    v,
                } => {
                    if has_pi {
                        if type_matches_or_ptr(types, func.values[*v].ty, &meta.pi_set) {
                            pi_aborts_unconditionally = true;
                        }
                        if variant.is_none() {
                            let peeled = types.peeled(func.values[*base].ty);
                            if meta.pi_tys.get(&peeled).is_some_and(|&(f, _)| f == *field) {
                                pi_writes_loc = true;
                            }
                        }
                    }
                }
                OpKind::Assert {
                    msg, track_caller, ..
                } => {
                    post_o_uses_item_deps = true;
                    if caller_tracks && !matches!(track_caller, CallerLocation::Site(_)) {
                        assert_loc_lang_fns.insert(assert_lang_fn_name(msg));
                    }
                }
                OpKind::Call {
                    callee,
                    args,
                    semantic,
                    track_caller,
                } => {
                    if semantic.host_payload().is_some() {
                        post_o_uses_item_deps = true;
                    }
                    if let RCallee::Direct { item, .. } = callee {
                        direct_callee_items.insert(*item);
                        if !matches!(track_caller, CallerLocation::NotTracked) {
                            tracked_direct_call_callees.insert(*item);
                        }
                    }
                    if caller_tracks
                        && matches!(track_caller, CallerLocation::Forward | CallerLocation::None)
                    {
                        match callee {
                            RCallee::Direct { item, .. } => {
                                direct_loc_forward_callees.insert(*item);
                            }
                            _ if matches!(track_caller, CallerLocation::Forward) => {
                                other_loc_forward_pins_self = true;
                            }
                            _ => {}
                        }
                    }
                    if has_pi
                        && args
                            .iter()
                            .any(|&a| type_matches_or_ptr(types, func.values[a].ty, &meta.pi_set))
                    {
                        match callee {
                            RCallee::Direct { link_name, .. } => {
                                if let Some(s) = interns.str(*link_name) {
                                    pi_call_direct_link_names.insert(JsName::new(s.to_owned()));
                                } else {
                                    pi_call_other_aborts = true;
                                }
                            }
                            RCallee::Foreign { symbol, .. } => {
                                if let Some(s) = interns.str(*symbol) {
                                    pi_call_foreign_symbols.insert(JsName::new(s.to_owned()));
                                } else {
                                    pi_call_other_aborts = true;
                                }
                            }
                            _ => {
                                pi_call_other_aborts = true;
                            }
                        }
                    }
                    if has_tw
                        && args
                            .iter()
                            .any(|&a| type_matches_or_ptr(types, func.values[a].ty, &meta.tw_set))
                    {
                        match callee {
                            RCallee::Direct { link_name, .. } => {
                                if let Some(s) = interns.str(*link_name) {
                                    tw_call_direct_link_names.insert(JsName::new(s.to_owned()));
                                } else {
                                    tw_aborts_unconditionally = true;
                                }
                            }
                            _ => {
                                tw_aborts_unconditionally = true;
                            }
                        }
                    }

                    // Host marker stub tracking + const_params call handling
                    let is_marker_call = semantic.host_payload().is_some()
                        || matches!(
                            callee,
                            RCallee::Direct { link_name, .. }
                                if interns
                                    .str(*link_name)
                                    .is_some_and(crate::lower::js::host::is_marker_name)
                        );
                    if is_marker_call {
                        if let RCallee::Direct { item, link_name } = callee {
                            let ln = interns.str(*link_name).map(|s| JsName::new(s.to_owned()));
                            host_marker_calls.push((*item, ln.clone()));
                            const_param_excluded_items.insert(*item);
                            if let Some(s) = ln {
                                const_param_excluded_names.insert(s);
                            }
                        }
                        if let Some(payload) = semantic.host_payload() {
                            for (_, helper) in payload.helpers() {
                                const_param_excluded_items.insert(helper.item);
                                if let Some(s) = interns.str(helper.link_name) {
                                    const_param_excluded_names.insert(JsName::new(s.to_owned()));
                                }
                            }
                        }
                        record_val_callables(
                            args,
                            op.result,
                            &mut const_param_excluded_items,
                            &mut const_param_excluded_defs,
                        );
                    } else if let CallSemantic::Standard(
                        StandardOperation::SliceSort | StandardOperation::SliceSortCmp,
                    ) = semantic
                    {
                        if let RCallee::Direct { item, link_name } = callee {
                            const_param_excluded_items.insert(*item);
                            if let Some(s) = interns.str(*link_name) {
                                const_param_excluded_names.insert(JsName::new(s.to_owned()));
                            }
                        }
                        record_val_callables(
                            args,
                            None,
                            &mut const_param_excluded_items,
                            &mut const_param_excluded_defs,
                        );
                    } else if let RCallee::Direct { item, link_name } = callee {
                        let arg_consts = if args.is_empty() {
                            Vec::new()
                        } else {
                            let info = def_info.as_ref().expect(
                                "invariant: def_info built when non-empty direct call exists",
                            );
                            args.iter()
                                .map(|&a| func_const_scalar_u128(func, info, a))
                                .collect()
                        };
                        const_param_direct_calls.push(ConstParamDirectCall {
                            callee: *item,
                            link_name: interns.str(*link_name).map(|s| JsName::new(s.to_owned())),
                            arg_consts,
                        });
                    }
                }
                OpKind::NativeRc(rc) if has_pi || has_tw => {
                    rc.for_each_use(|a| {
                        let ty = func.values[a].ty;
                        if has_pi && type_matches_or_ptr(types, ty, &meta.pi_set) {
                            pi_aborts_unconditionally = true;
                        }
                        if has_tw && type_matches_or_ptr(types, ty, &meta.tw_set) {
                            tw_aborts_unconditionally = true;
                        }
                    });
                }
                OpKind::NativeVec(nv) if has_pi || has_tw => {
                    nv.action.for_each_use(|a| {
                        let ty = func.values[a].ty;
                        if has_pi && type_matches_or_ptr(types, ty, &meta.pi_set) {
                            pi_aborts_unconditionally = true;
                        }
                        if has_tw && type_matches_or_ptr(types, ty, &meta.tw_set) {
                            tw_aborts_unconditionally = true;
                        }
                    });
                }
                OpKind::SoaVec(soa) if has_pi || has_tw => {
                    soa.action.for_each_use(|a| {
                        let ty = func.values[a].ty;
                        if has_pi && type_matches_or_ptr(types, ty, &meta.pi_set) {
                            pi_aborts_unconditionally = true;
                        }
                        if has_tw && type_matches_or_ptr(types, ty, &meta.tw_set) {
                            tw_aborts_unconditionally = true;
                        }
                    });
                }
                _ => {}
            }
        }
        if has_pi {
            if let RTerm::Return(Some(v)) = block.term {
                if type_matches_or_ptr(types, func.values[v].ty, &meta.pi_set) {
                    pi_aborts_unconditionally = true;
                }
            }
        }
    }

    let tw_dce_would_change = if has_tw && opts.check_tw_dce {
        let changed = matches!(
            vf.clone().try_pass_tracked_with_interns(interns, |fm| {
                let mut witnesses = Vec::new();
                crate::opt::dce::run_tracked_with_interns(
                    fm,
                    &interns.types,
                    interns,
                    &crate::opt::dce::Options::default(),
                    &mut witnesses,
                )
            }),
            Ok((_, true, _))
        );
        Some(changed)
    } else {
        None
    };

    const_param_excluded_items.extend(const_fn_items.iter().copied());
    const_param_excluded_items.extend(intrinsic_fallback_items.iter().copied());

    let mut flags = PostDceScanFlags::default();
    flags.set_if(PostDceScanFlags::POST_O_REPLACED_STUB, replaced_stub);
    flags.set_if(PostDceScanFlags::PI_SIG_USES_PI, pi_sig_uses_pi);
    flags.set_if(
        PostDceScanFlags::PI_ABORTS_UNCONDITIONALLY,
        pi_aborts_unconditionally,
    );
    flags.set_if(PostDceScanFlags::PI_CALL_OTHER_ABORTS, pi_call_other_aborts);
    flags.set_if(PostDceScanFlags::PI_WRITES_LOC, pi_writes_loc);
    flags.set_if(PostDceScanFlags::LAST_PARAM_UNUSED, last_param_unused);
    flags.set_if(
        PostDceScanFlags::USES_CALLER_LOC_INTRINSIC,
        uses_caller_loc_intrinsic,
    );
    flags.set_if(
        PostDceScanFlags::OTHER_LOC_FORWARD_PINS_SELF,
        other_loc_forward_pins_self,
    );
    flags.set_if(PostDceScanFlags::TW_SIG_USES_TW, tw_sig_uses_tw);
    flags.set_if(
        PostDceScanFlags::TW_ABORTS_UNCONDITIONALLY,
        tw_aborts_unconditionally,
    );
    flags.set_if(PostDceScanFlags::IS_F64_DISPLAY_SIG, is_f64_display_sig);
    flags.set_if(PostDceScanFlags::POST_O_HAS_PTR_COERCION, has_ptr_coercion);

    let pi_call_direct_link_names: Vec<JsName> = pi_call_direct_link_names.into_iter().collect();
    let pi_call_foreign_symbols: Vec<JsName> = pi_call_foreign_symbols.into_iter().collect();
    let const_fn_items: Vec<ItemId> = const_fn_items.into_iter().collect();
    let cast_fn_def_items: Vec<ItemId> = cast_fn_def_items.into_iter().collect();
    let intrinsic_fallback_items: Vec<ItemId> = intrinsic_fallback_items.into_iter().collect();
    let direct_loc_forward_callees: Vec<ItemId> = direct_loc_forward_callees.into_iter().collect();
    let assert_loc_lang_fns: Vec<&'static str> = assert_loc_lang_fns.into_iter().collect();
    let tracked_direct_call_callees: Vec<ItemId> =
        tracked_direct_call_callees.into_iter().collect();
    let tw_call_direct_link_names: Vec<JsName> = tw_call_direct_link_names.into_iter().collect();
    let direct_callee_items: Vec<ItemId> = direct_callee_items.into_iter().collect();
    let const_param_excluded_items: Vec<ItemId> = const_param_excluded_items.into_iter().collect();
    let const_param_excluded_names: Vec<JsName> = const_param_excluded_names.into_iter().collect();
    let const_param_excluded_defs: Vec<DefinitionId> =
        const_param_excluded_defs.into_iter().collect();

    let scan_content_hash = compute_scan_content_hash(
        func,
        meta,
        flags,
        &post_o_edges,
        &pi_call_direct_link_names,
        &pi_call_foreign_symbols,
        &const_fn_items,
        &cast_fn_def_items,
        &intrinsic_fallback_items,
        &direct_loc_forward_callees,
        &assert_loc_lang_fns,
        &tracked_direct_call_callees,
        tw_dce_would_change,
        &tw_call_direct_link_names,
        &direct_callee_items,
        &host_marker_calls,
        &const_param_excluded_items,
        &const_param_excluded_names,
        &const_param_excluded_defs,
        &const_param_direct_calls,
    );

    CachedPostDceFnScan {
        flags,
        post_o_edges,
        post_o_vtable_digest: opts.vtables.filter(|_| has_ptr_coercion).map(|(_, d)| d),
        post_o_item_deps_digest: (opts.vtables.is_some() && post_o_uses_item_deps)
            .then(|| hash_item_refs_and_deps(item)),
        pi_call_direct_link_names,
        pi_call_foreign_symbols,
        const_fn_items,
        cast_fn_def_items,
        intrinsic_fallback_items,
        direct_loc_forward_callees,
        assert_loc_lang_fns,
        tracked_direct_call_callees,
        tw_dce_would_change,
        tw_call_direct_link_names,
        direct_callee_items,
        host_marker_calls,
        const_param_excluded_items,
        const_param_excluded_names,
        const_param_excluded_defs,
        const_param_direct_calls,
        scan_content_hash,
    }
}

/// Builds or retrieves [`CachedPostDceFnScan`] for every live `Ok` function in `funcs` (cached
/// when `cache_ctx` is `Some`, parallelized across CPU cores for all misses).
pub(super) fn build_post_dce_fn_scans<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &'a BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    interns_meta: &InternsMetaMap<'a>,
    vtables: Option<VtableWithDigest<'a>>,
    check_tw_dce: bool,
    cache_ctx: Option<super::PostDceCacheCtx<'_>>,
) -> BTreeMap<JsName, Arc<CachedPostDceFnScan>> {
    let entries: Vec<(
        &JsName,
        &LinkItem,
        &VerifiedFunc<AbiRewritten>,
        &Interns,
        &InternsPostDceMeta,
    )> = funcs
        .iter()
        .filter_map(|(name, res)| {
            if !live.contains(name) {
                return None;
            }
            let vf = res.as_ref().ok()?;
            let item = table.get(name)?;
            let interns = item.jir.interns()?;
            let meta = interns_meta.get(interns)?;
            Some((name, item, vf, interns, meta))
        })
        .collect();

    let compute_post_o = vtables.is_some();
    let vtable_digest = vtables.map(|(_, d)| d);

    if let Some((fn_digest, cache)) = cache_ctx {
        let keys: Vec<Option<Hash128>> = entries
            .iter()
            .map(|&(name, _, _, _, meta)| {
                fn_digest(name).map(|d| {
                    let mode_bits = u8::from(!meta.pi_tys.is_empty())
                        | (u8::from(!meta.tw_tys.is_empty()) << 1)
                        | (u8::from(check_tw_dce) << 2)
                        | (u8::from(compute_post_o) << 3);
                    post_dce_local_cache_key(d, mode_bits)
                })
            })
            .collect();
        let present_keys: Vec<Hash128> = keys.iter().copied().flatten().collect();
        let mut hit_iter = cache.get_post_dce_local_batch(&present_keys).into_iter();
        let mut resolved: Vec<Option<Arc<CachedPostDceFnScan>>> = Vec::with_capacity(entries.len());
        let mut miss_indices: Vec<usize> = Vec::new();
        for (idx, key) in keys.iter().enumerate() {
            let item = entries[idx].1;
            let hit = if key.is_some() {
                hit_iter.next().flatten().filter(|scan| {
                    scan.flags.has(PostDceScanFlags::POST_O_REPLACED_STUB)
                        == is_replaced_boundary_stub(item)
                        && scan
                            .post_o_vtable_digest
                            .is_none_or(|d| Some(d) == vtable_digest)
                        && scan
                            .post_o_item_deps_digest
                            .is_none_or(|d| d == hash_item_refs_and_deps(item))
                })
            } else {
                None
            };
            if hit.is_none() {
                miss_indices.push(idx);
            }
            resolved.push(hit);
        }
        if !miss_indices.is_empty() {
            let compute_one = |&idx: &usize| -> (usize, Arc<CachedPostDceFnScan>) {
                let (_, item, vf, interns, meta) = entries[idx];
                let scan = extract_post_dce_fn_scan(
                    item,
                    vf,
                    interns,
                    meta,
                    ExtractPostDceOpts {
                        vtables,
                        check_tw_dce,
                    },
                );
                (idx, Arc::new(scan))
            };
            let computed = if miss_indices.len() > 16 && crate::par::num_threads() > 1 {
                crate::par::map(&miss_indices, compute_one)
            } else {
                miss_indices.iter().map(compute_one).collect()
            };
            let mut to_insert = Vec::with_capacity(computed.len());
            for (idx, scan) in computed {
                if let Some(k) = keys[idx] {
                    to_insert.push((k, Arc::clone(&scan)));
                }
                resolved[idx] = Some(scan);
            }
            if !to_insert.is_empty() {
                cache.insert_post_dce_local_batch(to_insert);
            }
        }
        return entries
            .into_iter()
            .zip(resolved)
            .map(|((name, _, _, _, _), slot)| {
                (
                    name.clone(),
                    slot.expect("invariant: every live Ok func produced CachedPostDceFnScan"),
                )
            })
            .collect();
    }

    let compute_one = |&(name, item, vf, interns, meta): &(
        &JsName,
        &LinkItem,
        &VerifiedFunc<AbiRewritten>,
        &Interns,
        &InternsPostDceMeta,
    )| {
        let scan = extract_post_dce_fn_scan(
            item,
            vf,
            interns,
            meta,
            ExtractPostDceOpts {
                vtables,
                check_tw_dce,
            },
        );
        (name.clone(), Arc::new(scan))
    };
    let results = if entries.len() > 32 && crate::par::num_threads() > 1 {
        crate::par::map(&entries, compute_one)
    } else {
        entries.iter().map(compute_one).collect()
    };
    results.into_iter().collect()
}

/// Re-extracts `scans[name]` after an in-place mutation during `post_dce` (never writes back into
/// the pre-mutation daemon cache).
pub(super) fn rescan_mutated_func<'a>(
    name: &JsName,
    table: &'a BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<AbiRewritten>, Decline>>,
    interns_meta: &InternsMetaMap<'a>,
    check_tw_dce: bool,
    scans: &mut BTreeMap<JsName, Arc<CachedPostDceFnScan>>,
) {
    let Some(item) = table.get(name) else {
        scans.remove(name);
        return;
    };
    let (Some(Ok(vf)), Some(interns)) = (funcs.get(name), item.jir.interns()) else {
        scans.remove(name);
        return;
    };
    let Some(meta) = interns_meta.get(interns) else {
        scans.remove(name);
        return;
    };
    let updated = extract_post_dce_fn_scan(
        item,
        vf,
        interns,
        meta,
        ExtractPostDceOpts {
            vtables: None,
            check_tw_dce,
        },
    );
    scans.insert(name.clone(), Arc::new(updated));
}
