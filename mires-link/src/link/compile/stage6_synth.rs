//! Stage 6 synthesized helper and constant installation (`$__mires_clone_*`, promoted constant
//! references, ES2018 BigInt support items, and enum representation sentinels).

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound;

use crate::diag::Sink;
use crate::item::{ItemKind, ItemMap, JsName, LinkItem, Linkage};
use crate::jsast;
use crate::lower::LoweredItem;
use crate::opt::OptStats;
use crate::opts::Opts;
use crate::plan::enum_repr::EnumReprPlan;
use crate::plan::flat_fields::FlatFieldsPlan;
use crate::plan::flat_i64_array::FlatI64ArrayPlan;
use crate::plan::pod_flat::PodFlatPlan;
use crate::plan::soa_vec::SoaPlan;

use super::commit::{expr_contains_bigint, refs_of, CommitAction};
use super::fat_region::LinkWorld;
use super::phase_c::{LoweredBody, LoweredRow, PhaseCRow};

pub(super) struct SyntheticNames {
    pub(super) bigint_names: Option<crate::lower::bigint::BigIntNames>,
}

pub(super) fn install_enum_sentinels(world: &mut LinkWorld<'_>, enum_plan: &EnumReprPlan) {
    for sentinel in enum_plan.synthesized_items() {
        world.insert_or_overwrite_item(sentinel);
    }
}

pub(super) fn make_generated_link_item(
    name: JsName,
    kind: ItemKind,
    refs: BTreeSet<JsName>,
    debug_path: &str,
) -> LinkItem {
    LinkItem {
        name,
        kind,
        js: String::new(),
        refs,
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: debug_path.to_owned(),
        crate_name: "generated".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    }
}

pub(super) struct EnumClonePlans<'a> {
    pub(super) pod_flat: Option<&'a PodFlatPlan>,
    pub(super) flat_i64_array: Option<&'a FlatI64ArrayPlan>,
    pub(super) flat_fields: Option<&'a FlatFieldsPlan>,
    pub(super) split_i64_fields: Option<&'a BTreeSet<(mires_object::jir::TypeId, u32)>>,
    pub(super) soa: Option<&'a SoaPlan>,
    pub(super) native_map_iters: Option<&'a BTreeSet<mires_object::jir::TypeId>>,
    pub(super) heap: Option<&'a crate::analysis::heap::HeapPlan>,
    pub(super) string_capacity_observed: Option<bool>,
}

pub(super) struct SynthWorldMut<'a> {
    pub(super) table: &'a mut BTreeMap<JsName, LinkItem>,
    pub(super) defined: &'a mut BTreeSet<JsName>,
    pub(super) live: &'a mut BTreeSet<JsName>,
    pub(super) synthesized_names: Option<&'a mut BTreeSet<JsName>>,
}

pub(super) fn install_enum_clone_helpers<'a>(
    world: &mut SynthWorldMut<'_>,
    lowered: &mut Vec<LoweredRow>,
    scan_items: impl IntoIterator<Item = &'a JsName>,
    clone_referenced: &BTreeSet<JsName>,
    plans: &EnumClonePlans<'_>,
) -> bool {
    install_enum_clone_helpers_with_collections(
        world,
        lowered,
        scan_items,
        clone_referenced,
        plans,
        None,
    )
}

pub(super) fn install_enum_clone_helpers_with_collections<'a>(
    world: &mut SynthWorldMut<'_>,
    lowered: &mut Vec<LoweredRow>,
    scan_items: impl IntoIterator<Item = &'a JsName>,
    clone_referenced: &BTreeSet<JsName>,
    plans: &EnumClonePlans<'_>,
    committed_collections: Option<
        &BTreeMap<mires_object::jir::TypeId, crate::lower::semantic_ops::map::NativeCollectionKind>,
    >,
) -> bool {
    if clone_referenced.is_empty() {
        return false;
    }
    let mut added = false;
    for (helper_name, helper_lowering) in
        crate::lower::js::value::needed_enum_clone_lowerings_for_table(
            world.table,
            scan_items,
            clone_referenced,
            crate::lower::js::value::FlatPlans {
                pod_flat: plans.pod_flat,
                flat_i64_array: plans.flat_i64_array,
                flat_fields: plans.flat_fields,
                split_i64_fields: plans.split_i64_fields,
                soa: plans.soa,
                native_map_iters: plans.native_map_iters,
                committed_collections,
                heap: plans.heap,
                string_capacity_observed: plans.string_capacity_observed,
            },
        )
    {
        world.defined.insert(helper_name.clone());
        world.live.insert(helper_name.clone());
        if let Some(synth) = world.synthesized_names.as_deref_mut() {
            synth.insert(helper_name.clone());
        }
        if let std::collections::btree_map::Entry::Vacant(slot) =
            world.table.entry(helper_name.clone())
        {
            slot.insert(make_generated_link_item(
                helper_name.clone(),
                ItemKind::Fn,
                helper_lowering.refs.clone(),
                "large enum clone helper",
            ));
            lowered.push(LoweredRow {
                name: helper_name,
                result: Ok(LoweredBody::from_item(helper_lowering, false)),
                stats: OptStats::default(),
                alloc: None,
            });
            added = true;
        }
    }
    added
}

pub(super) fn wrap_es2018_bigint_const(expr: jsast::Expr, es2018_target: bool) -> jsast::Expr {
    if !es2018_target || !expr_contains_bigint(&expr) {
        return expr;
    }
    let fallback = match &expr {
        jsast::Expr::Array(_) => jsast::array(Vec::new()),
        jsast::Expr::Object(_) => jsast::object(Vec::new()),
        _ => jsast::undefined(),
    };
    let has_bigint = jsast::binary(
        jsast::BinOp::StrictEq,
        jsast::unary(jsast::UnOp::TypeOf, jsast::id("BigInt")),
        jsast::string("function"),
    );
    jsast::cond(has_bigint, expr, fallback)
}

pub(super) fn install_hoisted_const_refs(
    table: &mut BTreeMap<JsName, LinkItem>,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    lowered: &mut Vec<LoweredRow>,
    const_refs: BTreeMap<JsName, jsast::Expr>,
    es2018_target: bool,
    mut synthesized_names: Option<&mut BTreeSet<JsName>>,
) -> bool {
    let mut added = false;
    for (const_name, expr) in const_refs {
        defined.insert(const_name.clone());
        live.insert(const_name.clone());
        if let Some(synth) = synthesized_names.as_deref_mut() {
            synth.insert(const_name.clone());
        }
        if let std::collections::btree_map::Entry::Vacant(slot) = table.entry(const_name.clone()) {
            let expr = wrap_es2018_bigint_const(expr, es2018_target);
            let decl = jsast::const_(const_name.as_str(), expr);
            let refs = refs_of(&decl, &const_name);
            slot.insert(make_generated_link_item(
                const_name.clone(),
                ItemKind::Const,
                refs.clone(),
                "hoisted constant reference",
            ));
            lowered.push(LoweredRow {
                name: const_name,
                result: Ok(LoweredBody::from_item(
                    LoweredItem {
                        decl,
                        refs,
                        names: Vec::new(),
                        loc: None,
                        dts: None,
                        zombies: Vec::new(),
                        js_alloc_origins: Vec::new(),
                        bigints: BTreeSet::new(),
                        hoisted_consts: BTreeMap::new(),
                    },
                    false,
                )),
                stats: OptStats::default(),
                alloc: None,
            });
            added = true;
        }
    }
    added
}

pub(super) fn hoist_bigints_in_lowered(
    lowered: &mut [LoweredRow],
    names: &crate::lower::bigint::BigIntNames,
    allow_parallel: bool,
) {
    let hoist_one = |row: &mut LoweredRow| {
        let Ok(lowering) = &mut row.result else {
            return;
        };
        if !matches!(lowering.decl.as_stmt(), jsast::Stmt::FunctionDecl { .. }) {
            return;
        }
        let prev_bigints = lowering.bigints.len();
        lowering.decl.edit_if_changed(|stmt| {
            crate::lower::bigint::hoist(stmt, names, &mut lowering.bigints);
            lowering.bigints.len() != prev_bigints
        });
        if !lowering.bigints.is_empty() {
            lowering.refs = refs_of(lowering.decl.as_stmt(), &row.name);
        }
    };
    if allow_parallel && lowered.len() > 256 && crate::par::num_threads() > 1 {
        crate::par::for_each_mut(lowered, hoist_one);
    } else {
        for row in lowered {
            hoist_one(row);
        }
    }
}

pub(super) fn install_bigint_support_items<'a>(
    dcx: &Sink,
    table: &mut BTreeMap<JsName, LinkItem>,
    defined: &mut BTreeSet<JsName>,
    live: &mut BTreeSet<JsName>,
    names: &crate::lower::bigint::BigIntNames,
    digits: impl IntoIterator<Item = &'a str>,
    opts: &Opts,
) -> bool {
    let digits: Vec<&'a str> = digits.into_iter().collect();
    if digits.is_empty() {
        return false;
    }
    let mut added = false;
    for constant in names
        .support(opts)
        .into_iter()
        .chain(digits.into_iter().filter_map(|d| names.item(d, opts)))
    {
        defined.insert(constant.name.clone());
        live.insert(constant.name.clone());
        match table.entry(constant.name.clone()) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(constant);
                added = true;
            }
            std::collections::btree_map::Entry::Occupied(slot) => {
                dcx.err(format!(
                    "mires: the BigInt constant hoist allocated the name `{}`, \
                     which the program already defines; this is a compiler bug, please report it",
                    slot.key().as_str()
                ));
            }
        }
    }
    added
}

pub(super) fn str_range_from(prefix: &str) -> (Bound<&str>, Bound<&str>) {
    (Bound::Included(prefix), Bound::Unbounded)
}

pub(super) fn collect_missing_enum_clone_refs_sparse(
    rows: &[PhaseCRow],
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeSet<JsName> {
    let prefix = crate::lower::js::value::LARGE_ENUM_CLONE_PREFIX;
    let mut out = BTreeSet::new();
    let mut scan_refs = |refs: &BTreeSet<JsName>| {
        if refs.is_empty() {
            return;
        }
        for r in refs
            .range::<str, _>(str_range_from(prefix))
            .take_while(|r| r.as_str().starts_with(prefix))
        {
            if !table.contains_key(r) {
                out.insert(r.clone());
            }
        }
    };
    for row in rows {
        match row {
            PhaseCRow::Retained(entry) => {
                if let Ok(lowering) = &entry.result {
                    scan_refs(&lowering.refs);
                }
            }
            PhaseCRow::Streamed { commit, .. } => {
                if let CommitAction::Applied(ready) = &commit.action {
                    scan_refs(&ready.refs);
                }
            }
            PhaseCRow::Declined { .. } => {}
        }
    }
    out
}

/// Collects only missing `$__mires_clone_*` helper references emitted by `lowered` (not already
/// defined in `table`), avoiding full-table `item.refs` and `table.keys()` clones on warm edits.
pub(super) fn collect_missing_enum_clone_refs(
    lowered: &[LoweredRow],
    table: &BTreeMap<JsName, LinkItem>,
) -> BTreeSet<JsName> {
    let prefix = crate::lower::js::value::LARGE_ENUM_CLONE_PREFIX;
    let mut out = BTreeSet::new();
    for row in lowered {
        let Ok(lowering) = &row.result else {
            continue;
        };
        if lowering.refs.is_empty() {
            continue;
        }
        for r in lowering
            .refs
            .range::<str, _>(str_range_from(prefix))
            .take_while(|r| r.as_str().starts_with(prefix))
        {
            if !out.contains(r) && !table.contains_key(r) {
                out.insert(r.clone());
            }
        }
    }
    out
}
