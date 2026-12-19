//! Whole-program flat interleaved `Int32Array(2 * N)` layout plan for concrete `[u64; N]` /
//! `[i64; N]` arrays (`1 <= N <= 256`).
//!
//! Selected array [`TypeId`]s lower to flat interleaved `Int32Array(2 * N)` storage (`[lo0, hi0,
//! lo1, hi1, ...]`) across all functions and structs in the program, allowing `&[u64; N]` /
//! `&mut [u64; N]` reads, writes, and whole-array transfers to operate directly in signed `Int32`
//! lanes with zero `BigInt` allocations.
//!
//! Fail-closed whole-program audit: any candidate `TypeId` that crosses an export/host/FFI/opaque
//! boundary, participates in non-`PtrMetadata` pointer coercions or reinterpreting casts, touches
//! raw pointers / `PointerForm::Slot` / raw-memory / volatile / atomic / comparison intrinsics,
//! produces an escaping element pointer, appears inside a `Union` / transparent union /
//! `UnsafeCell` / `Vtable`, or undergoes `SliceView` / `Subslice` / `Offset` / `RawView` is
//! disqualified independently of other distinct `[u64; M]` `TypeId`s.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::OnceLock;

use crate::decline::Decline;
use mires_jir_ssa::repr::{
    BlockTarget, CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue,
    StaticRef, StaticStep, TypeId, UnaryOp, VtableMethod,
};
use mires_object::jir::types::{
    AdtKind, BoundaryKind, FieldDescriptor, FieldKey, IntRepr, IntWidth, IteratorIdentity,
    PinnedBoundary, PointerForm, RepresentationCandidate, TypeDescriptor, TypeKind, TypeTable,
};
use mires_object::object::ItemKind;

use crate::analysis::byte_views::{
    build_vtable_ref_map, collect_unsize_vtables_with, intrinsic_never_uses_fallback,
    reachable_blocks,
};
use crate::analysis::heap::{is_unsafe_cell_descriptor, peel_ptr_pointee};
use crate::analysis::type_escape::{
    audit_post_ssa_boundaries, for_each_child_type, lookup_desc, peel_global,
    visit_reachable_types, ChildTypeMode, InternsKey, PostSsaBoundaryAudit, TypeCycleGuard,
    TypeEscapeAudit, TypeEscapeFlags,
};
use crate::item::{JsName, LinkItem};
use crate::lower::js::value;
use crate::opts::Opts;
use crate::plan::native_types::NativeBody;

/// Whole-program toggle enabling interleaved `Int32Array(2 * N)` lowering for `[u64; N]`/`[i64; N]`.
pub(crate) const FLAT_I64_ARRAY_LOWERING_READY: bool = true;

/// Maximum element count `N` eligible for interleaved `Int32Array(2 * N)` storage.
pub(crate) const MAX_FLAT_I64_ARRAY_LEN: usize = 256;

fn flat_i64_array_debug() -> bool {
    static DEBUG: OnceLock<bool> = OnceLock::new();
    *DEBUG.get_or_init(|| std::env::var_os("MIRES_FLAT_I64_ARRAY_DEBUG").is_some())
}

/// Layout metadata for one committed `[u64; N]` or `[i64; N]` [`TypeId`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FlatI64ArrayInfo {
    /// Element count `N` (`1..=256`); backing `Int32Array` has `2 * len` signed 32-bit lanes.
    pub len: usize,
    /// `false` for `u64`, `true` for `i64`.
    pub signed: bool,
    /// Canonical `u64` or `i64` element [`TypeId`].
    pub elem_ty: TypeId,
}

/// Whole-program plan of `[u64; N]` / `[i64; N]` types lowered as interleaved `Int32Array(2 * N)`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct FlatI64ArrayPlan {
    infos: BTreeMap<TypeId, FlatI64ArrayInfo>,
}

impl FlatI64ArrayPlan {
    #[cfg(test)]
    pub(crate) fn from_infos(infos: BTreeMap<TypeId, FlatI64ArrayInfo>) -> Self {
        Self { infos }
    }

    pub fn is_empty(&self) -> bool {
        self.infos.is_empty()
    }

    pub fn contains(&self, table: &TypeTable, ty: TypeId) -> bool {
        self.info(table, ty).is_some()
    }

    pub fn info(&self, table: &TypeTable, ty: TypeId) -> Option<FlatI64ArrayInfo> {
        if self.infos.is_empty() || table.crosses_transparent_union(ty) {
            return None;
        }
        self.infos.get(&table.peeled(ty)).copied()
    }

    pub fn types(&self) -> impl Iterator<Item = TypeId> + '_ {
        self.infos.keys().copied()
    }

    #[cfg(test)]
    pub fn committed_types(&self) -> &BTreeMap<TypeId, FlatI64ArrayInfo> {
        &self.infos
    }

    /// Computes the fail-closed whole-program [`FlatI64ArrayPlan`] over post-SSA `live` items.
    pub fn analyze<F: Borrow<Func>, V>(
        table: &BTreeMap<JsName, LinkItem>,
        funcs: &BTreeMap<JsName, Result<F, Decline>>,
        repr_bodies: &BTreeMap<JsName, V>,
        live: &BTreeSet<JsName>,
        opts: &Opts,
    ) -> Self {
        let debug = flat_i64_array_debug();

        // 1. Fast read-only candidate pre-check across live universes (<1 ms when none exist,
        //    avoiding `audit_post_ssa_boundaries` and `merge_universes` descriptor cloning).
        let universes = collect_unique_universes(table, live);
        if universes.is_empty() || !universes_have_any_candidate(&universes) {
            return Self::default();
        }

        // 2. Fail-closed item-boundary audit: any live opaque item clears the entire plan.
        let mut boundary_audit = match audit_post_ssa_boundaries(
            table,
            funcs,
            repr_bodies,
            live,
            opts,
            is_synthesized_opaque,
        ) {
            PostSsaBoundaryAudit::Complete(audit) => audit,
            PostSsaBoundaryAudit::OpaqueItem { item, reason } => {
                if debug {
                    eprintln!("[flat_i64_array] CLEAR ALL: {reason} ({item})");
                }
                return Self::default();
            }
        };

        // 3. Merge global descriptors across live universes and discover `[u64|i64; 1..=256]`
        //    candidates.
        let MergedUniverse {
            global,
            unsafe_cells,
            export_schema_roots,
            mut disqualified,
        } = merge_universes(&universes);

        let mut candidates = discover_candidates(&global, &unsafe_cells);
        for &bad in &disqualified {
            if debug && candidates.contains_key(&bad) {
                eprintln!("[flat_i64_array] REJECT {bad:?}: cross-universe descriptor mismatch");
            }
            candidates.remove(&bad);
        }
        if candidates.is_empty() {
            return Self::default();
        }

        // 4. Cross-universe layout consistency.
        let before_consistency = debug.then(|| disqualified.clone());
        check_universe_consistency(&universes, &candidates, &mut disqualified);
        if let Some(before) = before_consistency {
            for &ty in disqualified.difference(&before) {
                if candidates.contains_key(&ty) {
                    eprintln!("[flat_i64_array] REJECT {ty:?}: universe layout mismatch");
                }
            }
        }

        // Precompute the exact set of `TypeId`s from which any candidate is transitively reachable
        // under `ChildTypeMode::Full` so unrelated descriptor/op/function audits short-circuit in
        // O(1) without traversing large unrelated AST type graphs.
        let candidate_bearing = compute_candidate_bearing(&universes, &candidates);

        // 5. Structural descriptor disqualifiers: unions, transparent unions, `UnsafeCell`,
        //    raw pointers to candidate arrays/slices, and `PointerForm::Slot` references.
        let before_desc = debug.then(|| disqualified.clone());
        audit_descriptor_disqualifiers(
            &global,
            &unsafe_cells,
            &candidates,
            &candidate_bearing,
            &mut disqualified,
        );
        if let Some(before) = before_desc {
            for &ty in disqualified.difference(&before) {
                if candidates.contains_key(&ty) {
                    eprintln!(
                        "[flat_i64_array] REJECT {ty:?}: descriptor (union/UnsafeCell/raw-ptr/Slot-ref)"
                    );
                }
            }
        }

        // 6. Export/host/vtable boundary propagation + whole-program SSA & static audit.
        for (ty, interns) in export_schema_roots {
            if candidate_bearing.contains(&ty) {
                boundary_audit.mark_closure(ty, TypeEscapeFlags::EXPORTED, interns, &global);
            }
        }
        audit_live_items(
            table,
            funcs,
            repr_bodies,
            live,
            &global,
            &candidates,
            &candidate_bearing,
            &mut boundary_audit,
            &mut disqualified,
            debug,
        );

        let escape_mask = TypeEscapeFlags::BOUNDARY_WALK | TypeEscapeFlags::VTABLE_CONCRETE;
        let boundary_seeds: Vec<TypeId> = boundary_audit
            .types_with_closure_flags(escape_mask)
            .filter(|ty| candidate_bearing.contains(ty))
            .collect();
        for ty in boundary_seeds {
            boundary_audit.mark_closure_global(ty, escape_mask, &global);
        }
        for &ty in candidates.keys() {
            if boundary_audit.intersects(ty, escape_mask) {
                if debug && !disqualified.contains(&ty) {
                    eprintln!(
                        "[flat_i64_array] REJECT {ty:?}: boundary escape ({:?})",
                        boundary_audit.flags(ty),
                    );
                }
                disqualified.insert(ty);
            }
        }

        for &bad in &disqualified {
            candidates.remove(&bad);
        }
        if debug && !candidates.is_empty() {
            for (ty, info) in &candidates {
                eprintln!(
                    "[flat_i64_array] SELECTED {:?}: len={} signed={}",
                    ty, info.len, info.signed,
                );
            }
        }
        Self { infos: candidates }
    }
}

/// Computes the deterministic post-Phase-O live item set reachable from program roots using
/// post-O JIR-R [`Func`] IR edges rather than stale pre-inline `LinkItem::refs`.
///
/// Fails closed: any live item lacking post-O JIR-R IR or `Interns` (non-`Fn` items, declined
/// functions, compiler-synthesized marshal/codec stubs, or functions containing raw host ops or
/// unresolved closure coercions) falls back to its recorded `item.refs` intersected with `live`.
pub(crate) fn compute_post_o_ir_live_set<F: Borrow<Func>>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, NativeBody>,
    live: &BTreeSet<JsName>,
    opts: &Opts,
) -> BTreeSet<JsName> {
    let seeds: Vec<JsName> = crate::analysis::reach::root_seeds(table, &opts.roots, true)
        .into_iter()
        .filter(|name| live.contains(name))
        .collect();
    if seeds.is_empty() {
        return live.clone();
    }

    let vtables = build_vtable_ref_map(table);
    let mut visited: BTreeSet<JsName> = BTreeSet::new();
    let mut queue: VecDeque<JsName> = VecDeque::new();
    for seed in seeds {
        if visited.insert(seed.clone()) {
            queue.push_back(seed);
        }
    }

    while let Some(name) = queue.pop_front() {
        let mut enqueue_str = |sym: &str| {
            if let Some(live_name) = live.get(sym) {
                if visited.insert(live_name.clone()) {
                    queue.push_back(live_name.clone());
                }
            }
        };

        if let Some(body) = repr_bodies.get(&name) {
            for ident in crate::analysis::reach::native_body_idents(body) {
                enqueue_str(ident.as_str());
            }
            continue;
        }
        let Some(item) = table.get(&name) else {
            continue;
        };
        if item.kind == ItemKind::Fn {
            let is_replaced_boundary_stub = matches!(
                item.jir.semantic(),
                Some(
                    BodySemantic::JsExportOut
                        | BodySemantic::JsMarshalToJs
                        | BodySemantic::JsMarshalFromJs
                        | BodySemantic::JsCodecToJs
                        | BodySemantic::JsCodecFromJs
                )
            );
            if !is_replaced_boundary_stub {
                if let (Some(Ok(func)), Some(interns)) = (funcs.get(&name), item.jir.interns()) {
                    expand_post_o_func_refs(
                        item,
                        func.borrow(),
                        interns,
                        &vtables,
                        &mut enqueue_str,
                    );
                    continue;
                }
            }
        }
        expand_non_fn_or_fallback_refs(item, &mut enqueue_str);
    }

    if flat_i64_array_debug() {
        eprintln!(
            "[flat_i64_array] post_o_ir_live: {} -> {} items",
            live.len(),
            visited.len(),
        );
    }
    visited
}

fn expand_non_fn_or_fallback_refs(item: &LinkItem, enqueue: &mut impl FnMut(&str)) {
    for r in &item.refs {
        enqueue(r.as_str());
    }
    let Some(interns) = item.jir.interns() else {
        return;
    };
    let Some(body) = item.jir.body() else {
        return;
    };
    match body {
        Body::Vtable(vtable) => {
            if let Some(drop_fn) = vtable.drop_in_place {
                if let Some(s) = interns.str(drop_fn.link_name) {
                    enqueue(s);
                }
            }
            for method in &vtable.methods {
                match method {
                    VtableMethod::Method(target) => {
                        if let Some(s) = interns.str(target.link_name) {
                            enqueue(s);
                        }
                    }
                    VtableMethod::TraitVPtr(vptr) => {
                        if let Some(s) = interns.str(*vptr) {
                            enqueue(s);
                        }
                    }
                    VtableMethod::Vacant => {}
                }
            }
        }
        Body::Static(stat) => {
            collect_const_tree_symbols(&stat.init, interns, enqueue);
        }
        Body::Function(_) => {}
    }
}

fn expand_post_o_func_refs(
    item: &LinkItem,
    func: &Func,
    interns: &Interns,
    vtables: &BTreeMap<(TypeId, Option<DefinitionId>), &JsName>,
    enqueue: &mut impl FnMut(&str),
) {
    let mut fallback_to_item_refs = false;
    let mut assert_lang_fns: BTreeSet<&'static str> = BTreeSet::new();

    for block_id in reachable_blocks(func, &interns.types) {
        let Some(block) = func.blocks.get(block_id) else {
            continue;
        };
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Call {
                    callee, semantic, ..
                } => {
                    if let CallSemantic::Host(payload) = semantic {
                        fallback_to_item_refs = true;
                        for (_, helper) in payload.helpers() {
                            if let Some(s) = interns.str(helper.link_name) {
                                enqueue(s);
                            }
                        }
                    }
                    match callee {
                        RCallee::Direct { link_name, .. } => {
                            if let Some(s) = interns.str(*link_name) {
                                enqueue(s);
                            }
                        }
                        RCallee::Foreign { symbol, .. } => {
                            if let Some(s) = interns.str(*symbol) {
                                enqueue(s);
                            }
                        }
                        RCallee::Indirect { .. }
                        | RCallee::Virtual { .. }
                        | RCallee::Runtime { .. }
                        | RCallee::Nop => {}
                    }
                }
                OpKind::Intrinsic {
                    name,
                    fallback,
                    args,
                    ..
                } => {
                    let intr_name = interns.str(*name);
                    if intr_name == Some("const_eval_select") {
                        if let Some(&rt_arg) = args.get(2) {
                            if let Some(ty) = func.ty(rt_arg) {
                                if let Some(TypeKind::FnDef {
                                    instance: Some(d), ..
                                }) = value::kind(&interns.types, interns.types.peeled(ty))
                                {
                                    if let Some(s) = interns.str(d.link_name) {
                                        enqueue(s);
                                    }
                                }
                            }
                        }
                    }
                    if !intr_name.is_some_and(intrinsic_never_uses_fallback) {
                        if let Some(d) = fallback {
                            if let Some(s) = interns.str(d.link_name) {
                                enqueue(s);
                            }
                        }
                    }
                }
                OpKind::Host { payload, .. } => {
                    fallback_to_item_refs = true;
                    for (_, helper) in payload.helpers() {
                        if let Some(s) = interns.str(helper.link_name) {
                            enqueue(s);
                        }
                    }
                }
                OpKind::Drop {
                    glue: DropGlue::Direct(target),
                    ..
                } => {
                    if let Some(s) = interns.str(target.link_name) {
                        enqueue(s);
                    }
                }
                OpKind::Const(tree) => {
                    collect_const_tree_symbols(tree, interns, enqueue);
                }
                OpKind::VtableEq { vtable, .. } => {
                    if let Some(s) = interns.str(*vtable) {
                        enqueue(s);
                    }
                }
                OpKind::Cast { kind, from, to, .. } => {
                    match value::kind(&interns.types, interns.types.peeled(*from)) {
                        Some(TypeKind::FnDef {
                            instance: Some(d), ..
                        }) => {
                            if let Some(s) = interns.str(d.link_name) {
                                enqueue(s);
                            }
                        }
                        Some(TypeKind::Closure {
                            fn_pointer_shim: Some(shim),
                            ..
                        }) => {
                            if let Some(s) = interns.str(shim.link_name) {
                                enqueue(s);
                            }
                        }
                        Some(TypeKind::Closure {
                            fn_pointer_shim: None,
                            ..
                        }) => {
                            fallback_to_item_refs = true;
                        }
                        _ => {}
                    }
                    if *kind == CastKind::PointerCoercion {
                        let mut unsize_vtables = BTreeSet::new();
                        collect_unsize_vtables_with(
                            &interns.types,
                            *from,
                            *to,
                            &mut |concrete, principal| {
                                vtables.get(&(concrete, principal)).map(|n| n.as_str())
                            },
                            &mut unsize_vtables,
                            0,
                        );
                        for vname in unsize_vtables {
                            enqueue(vname);
                        }
                    }
                }
                OpKind::Assert { msg, .. } => {
                    assert_lang_fns.insert(crate::lower::js::emit::panic_function(msg));
                }
                _ => {}
            }
        }
    }

    if fallback_to_item_refs {
        for r in &item.refs {
            enqueue(r.as_str());
        }
    } else if !assert_lang_fns.is_empty() {
        let deps = item.jir.summary().into_iter().flat_map(|s| s.deps.iter());
        for dep in deps.chain(item.refs.iter()) {
            if assert_lang_fns
                .iter()
                .any(|&lang_fn| crate::lower::js::emit::names_lang_fn(dep.as_str(), lang_fn))
            {
                enqueue(dep.as_str());
            }
        }
    }
}

fn collect_const_tree_symbols(root: &ConstTree, interns: &Interns, enqueue: &mut impl FnMut(&str)) {
    let mut stack = vec![root];
    while let Some(tree) = stack.pop() {
        match tree {
            ConstTree::Global { target, .. } => {
                if let Some(s) = target.link_name().and_then(|id| interns.str(id)) {
                    enqueue(s);
                }
            }
            ConstTree::StaticField { target, .. } | ConstTree::StaticSlice { target, .. } => {
                if let Some(s) = interns.str(target.link_name) {
                    enqueue(s);
                }
            }
            ConstTree::Dyn { data, vtable, .. } => {
                if let Some(s) = interns.str(*vtable) {
                    enqueue(s);
                }
                stack.push(data);
            }
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Aggregate(subs)
            | ConstTree::Variant { fields: subs, .. }
            | ConstTree::Slice(subs)
            | ConstTree::ConstSlot { elements: subs, .. } => {
                stack.extend(subs.iter());
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. } => {}
        }
    }
}

/// Returns `true` iff `from_ty` is structurally `[MaybeUninit<elem>; N]` matching `flat_info`:
/// a fixed-length array of length `flat_info.len` whose element is a `transparent` `AdtKind::Union`
/// with a single non-ZST payload field peeling to `flat_info.elem_ty`.
pub(crate) fn is_maybe_uninit_array_of(
    types: &TypeTable,
    from_ty: TypeId,
    flat_info: FlatI64ArrayInfo,
) -> bool {
    is_maybe_uninit_array_with(
        from_ty,
        flat_info,
        &|t| types.get(t),
        &|t| types.peeled(t),
        &|t| types.crosses_transparent_union(t),
    )
}

fn is_maybe_uninit_array_of_global(
    types: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    from_ty: TypeId,
    flat_info: FlatI64ArrayInfo,
) -> bool {
    is_maybe_uninit_array_with(
        from_ty,
        flat_info,
        &|t| lookup_desc(t, types, global),
        &|t| {
            if types.get(t).is_some() {
                types.peeled(t)
            } else {
                peel_global(t, global)
            }
        },
        &|t| {
            lookup_desc(t, types, global).is_some_and(|d| d.js.crosses_transparent_union)
                || types.crosses_transparent_union(t)
        },
    )
}

fn is_maybe_uninit_array_with<'a>(
    from_ty: TypeId,
    flat_info: FlatI64ArrayInfo,
    lookup: &impl Fn(TypeId) -> Option<&'a TypeDescriptor>,
    peel: &impl Fn(TypeId) -> TypeId,
    crosses_union: &impl Fn(TypeId) -> bool,
) -> bool {
    if crosses_union(from_ty) {
        return false;
    }
    let from_peeled = peel(from_ty);
    let Some(from_desc) = lookup(from_peeled) else {
        return false;
    };
    let TypeKind::Array { element, length } = from_desc.kind else {
        return false;
    };
    if length as usize != flat_info.len {
        return false;
    }
    let Some(expected_bytes) = length.checked_mul(8) else {
        return false;
    };
    if from_desc.layout.size() != Some(expected_bytes) {
        return false;
    }
    let Some(elem_desc) = lookup(element) else {
        return false;
    };
    let TypeKind::Adt {
        kind: AdtKind::Union { fields, .. },
        ..
    } = &elem_desc.kind
    else {
        return false;
    };
    let Some(tf) = elem_desc.js.transparent else {
        return false;
    };
    let single_non_zst = fields.iter().enumerate().all(|(idx, f)| {
        idx == tf.field as usize || lookup(f.ty).is_some_and(|d| d.layout.is_zst())
    });
    single_non_zst
        && elem_desc.js.crosses_transparent_union
        && elem_desc.layout.size() == Some(8)
        && !elem_desc.layout.needs_drop()
        && !elem_desc.layout.has_own_drop()
        && !crosses_union(tf.ty)
        && peel(tf.ty) == flat_info.elem_ty
}

/// Extracts exact 64-bit element bit patterns for a constant [`ConstTree`] at a committed
/// [`FlatI64ArrayInfo`], or returns `None` if `tree` contains non-scalar/unsupported leaves.
///
/// Shared between [`FlatI64ArrayPlan::analyze`] (fail-closed audit) and
/// `lower::js::constant::flat_i64_array_const_expr` so both agree 100% on accepted constants.
pub(crate) fn extract_const_i64_array_bits(
    info: FlatI64ArrayInfo,
    tree: &ConstTree,
    table: &TypeTable,
) -> Option<Vec<u64>> {
    match tree {
        ConstTree::Unit => Some(vec![0u64; info.len]),
        ConstTree::Scalar { bits, .. } if info.len == 1 => Some(vec![*bits as u64]),
        ConstTree::Aggregate(elems) | ConstTree::Slice(elems) if elems.len() == info.len => {
            let mut out = Vec::with_capacity(info.len);
            for elem in elems {
                out.push(extract_const_i64_elem_bits(elem, info.elem_ty, table)?);
            }
            Some(out)
        }
        _ => None,
    }
}

fn extract_const_i64_elem_bits(
    mut tree: &ConstTree,
    mut ty: TypeId,
    table: &TypeTable,
) -> Option<u64> {
    for _ in 0..16 {
        let desc = table.get(ty)?;
        if desc.js.crosses_transparent_union {
            return None;
        }
        if let Some(inner) = desc.js.transparent {
            if let ConstTree::Aggregate(fields) = tree {
                if let TypeKind::Adt {
                    kind:
                        AdtKind::Struct {
                            fields: sfields, ..
                        },
                    ..
                } = &desc.kind
                {
                    if fields.len() == sfields.len() {
                        if let Some(sub) = fields.get(inner.field as usize) {
                            tree = sub;
                        }
                    }
                }
            }
            ty = inner.ty;
            continue;
        }
        if let TypeKind::Pattern(base) = desc.kind {
            ty = base;
            continue;
        }
        break;
    }
    let desc = table.get(ty)?;
    if !matches!(
        desc.kind,
        TypeKind::Integer {
            width: IntWidth::W64,
            ..
        }
    ) {
        return None;
    }
    match tree {
        ConstTree::Scalar { bits, .. } => Some(*bits as u64),
        ConstTree::Unit => Some(0),
        _ => None,
    }
}

fn is_synthesized_opaque(name: &str, item: &LinkItem) -> bool {
    match item.kind {
        ItemKind::Fn => crate::lower::js::i64_pair::HELPER_NAMES.contains(&name),
        _ => {
            crate::lower::js::i64_pair::HELPER_NAMES.contains(&name)
                || (item.jir.summary().is_none() && item.jir.interns().is_none())
        }
    }
}

fn is_raw_alloc_symbol(name: &str) -> bool {
    (name.contains("__rust_alloc") && !name.contains("__rust_alloc_error_handler"))
        || name.contains("__rust_dealloc")
        || name.contains("__rust_realloc")
}

fn universes_have_any_candidate(universes: &[&Interns]) -> bool {
    for &interns in universes {
        let types = &interns.types;
        for desc in types.iter() {
            let TypeKind::Array { element, length } = desc.kind else {
                continue;
            };
            if !(1..=MAX_FLAT_I64_ARRAY_LEN as u64).contains(&length) {
                continue;
            }
            if desc.js.peeled != desc.id
                || desc.js.transparent.is_some()
                || desc.js.crosses_transparent_union
                || desc.js.unsized_tail.is_some()
                || !desc.js.is_indirect
                || !desc.layout.is_sized()
                || desc.layout.is_zst()
                || desc.layout.needs_drop()
                || desc.layout.has_own_drop()
                || desc.candidate() != RepresentationCandidate::None
                || desc.boundary() != PinnedBoundary::None
                || desc.boundary_kind() != BoundaryKind::None
                || desc.iterator() != IteratorIdentity::None
            {
                continue;
            }
            let elem_ok = types.get(element).is_none_or(|ed| {
                matches!(
                    ed.kind,
                    TypeKind::Integer {
                        width: IntWidth::W64,
                        ..
                    }
                ) && ed.js.peeled == ed.id
                    && ed.js.transparent.is_none()
                    && !ed.js.crosses_transparent_union
                    && ed.layout.size() == Some(8)
                    && !ed.layout.needs_drop()
                    && !ed.layout.has_own_drop()
            });
            if elem_ok {
                return true;
            }
        }
    }
    false
}

fn compute_candidate_bearing(
    universes: &[&Interns],
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
) -> BTreeSet<TypeId> {
    let mut rev: BTreeMap<TypeId, Vec<TypeId>> = BTreeMap::new();
    for &interns in universes {
        for desc in interns.types.iter() {
            let parent = desc.id;
            for_each_child_type(desc, Some(interns), ChildTypeMode::Full, |child| {
                if child != parent {
                    rev.entry(child).or_default().push(parent);
                }
            });
        }
    }
    let mut bearing: BTreeSet<TypeId> = candidates.keys().copied().collect();
    let mut stack: Vec<TypeId> = candidates.keys().copied().collect();
    while let Some(ty) = stack.pop() {
        if let Some(parents) = rev.get(&ty) {
            for &parent in parents {
                if bearing.insert(parent) {
                    stack.push(parent);
                }
            }
        }
    }
    bearing
}

fn collect_unique_universes<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
) -> Vec<&'a Interns> {
    let mut universes = Vec::new();
    let mut seen = BTreeSet::new();
    for name in live {
        let Some(interns) = table.get(name).and_then(|item| item.jir.interns()) else {
            continue;
        };
        if seen.insert(InternsKey::of(interns)) {
            universes.push(interns);
        }
    }
    universes
}

struct MergedUniverse<'a> {
    global: BTreeMap<TypeId, TypeDescriptor>,
    unsafe_cells: BTreeSet<TypeId>,
    export_schema_roots: Vec<(TypeId, &'a Interns)>,
    disqualified: BTreeSet<TypeId>,
}

fn merge_universes<'a>(universes: &[&'a Interns]) -> MergedUniverse<'a> {
    let mut global: BTreeMap<TypeId, TypeDescriptor> = BTreeMap::new();
    let mut unsafe_cells = BTreeSet::new();
    let mut export_schema_roots = Vec::new();
    let mut disqualified = BTreeSet::new();

    for &interns in universes {
        for desc in interns.types.iter() {
            if is_unsafe_cell_descriptor(desc, interns) {
                unsafe_cells.insert(desc.id);
            }
            if interns.export_schema(desc.id).is_some() {
                export_schema_roots.push((desc.id, interns));
            }
            match global.get(&desc.id) {
                Some(existing) => {
                    if !descriptors_structurally_agree(existing, desc) {
                        disqualified.insert(desc.id);
                    }
                }
                None => {
                    global.insert(desc.id, desc.clone());
                }
            }
        }
    }

    MergedUniverse {
        global,
        unsafe_cells,
        export_schema_roots,
        disqualified,
    }
}

fn descriptors_structurally_agree(a: &TypeDescriptor, b: &TypeDescriptor) -> bool {
    if a.layout != b.layout
        || a.js.is_indirect != b.js.is_indirect
        || a.js.transparent != b.js.transparent
        || a.js.peeled != b.js.peeled
        || a.js.unsized_tail != b.js.unsized_tail
        || a.js.crosses_transparent_union != b.js.crosses_transparent_union
        || a.js.pointer_form != b.js.pointer_form
        || a.candidate() != b.candidate()
        || a.boundary() != b.boundary()
        || a.boundary_kind() != b.boundary_kind()
        || a.iterator() != b.iterator()
        || a.abi() != b.abi()
    {
        return false;
    }
    let fields_agree = |fa: &[FieldDescriptor], fb: &[FieldDescriptor]| {
        fa.len() == fb.len()
            && fa
                .iter()
                .zip(fb.iter())
                .all(|(x, y)| x.ty == y.ty && x.offset == y.offset)
    };
    match (&a.kind, &b.kind) {
        (
            TypeKind::Adt {
                def: da,
                kind: AdtKind::Struct { fields: fa, .. },
                ..
            },
            TypeKind::Adt {
                def: db,
                kind: AdtKind::Struct { fields: fb, .. },
                ..
            },
        ) => da == db && fields_agree(fa, fb),
        (TypeKind::Tuple(ea), TypeKind::Tuple(eb)) => {
            ea == eb && fields_agree(&a.js.fields, &b.js.fields)
        }
        (
            TypeKind::Array {
                element: ea,
                length: la,
            },
            TypeKind::Array {
                element: eb,
                length: lb,
            },
        ) => ea == eb && la == lb,
        (
            TypeKind::Integer {
                signed: sa,
                width: wa,
            },
            TypeKind::Integer {
                signed: sb,
                width: wb,
            },
        ) => sa == sb && wa == wb,
        (TypeKind::Pattern(pa), TypeKind::Pattern(pb)) => pa == pb,
        (ka, kb) => std::mem::discriminant(ka) == std::mem::discriminant(kb),
    }
}

fn classify_flat_i64_array<'a>(
    desc: &'a TypeDescriptor,
    lookup: &impl Fn(TypeId) -> Option<&'a TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
) -> Option<FlatI64ArrayInfo> {
    if desc.js.peeled != desc.id
        || desc.js.transparent.is_some()
        || desc.js.crosses_transparent_union
        || desc.js.unsized_tail.is_some()
        || !desc.js.is_indirect
        || !desc.layout.is_sized()
        || desc.layout.is_zst()
        || desc.layout.needs_drop()
        || desc.layout.has_own_drop()
        || desc.candidate() != RepresentationCandidate::None
        || desc.boundary() != PinnedBoundary::None
        || desc.boundary_kind() != BoundaryKind::None
        || desc.iterator() != IteratorIdentity::None
        || unsafe_cells.contains(&desc.id)
    {
        return None;
    }
    let TypeKind::Array { element, length } = desc.kind else {
        return None;
    };
    if length == 0 || length > MAX_FLAT_I64_ARRAY_LEN as u64 {
        return None;
    }
    let expected_bytes = length.checked_mul(8)?;
    if desc.layout.size() != Some(expected_bytes) {
        return None;
    }
    if unsafe_cells.contains(&element) {
        return None;
    }
    let elem_desc = lookup(element)?;
    if elem_desc.js.peeled != elem_desc.id
        || elem_desc.js.transparent.is_some()
        || elem_desc.js.crosses_transparent_union
        || elem_desc.layout.size() != Some(8)
        || elem_desc.layout.needs_drop()
        || elem_desc.layout.has_own_drop()
    {
        return None;
    }
    let TypeKind::Integer {
        width: IntWidth::W64,
        signed,
    } = elem_desc.kind
    else {
        return None;
    };
    Some(FlatI64ArrayInfo {
        len: length as usize,
        signed,
        elem_ty: element,
    })
}

fn discover_candidates(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
) -> BTreeMap<TypeId, FlatI64ArrayInfo> {
    let mut candidates = BTreeMap::new();
    for desc in global.values() {
        if let Some(info) = classify_flat_i64_array(desc, &|ty| global.get(&ty), unsafe_cells) {
            candidates.insert(desc.id, info);
        }
    }
    candidates
}

fn check_universe_consistency(
    universes: &[&Interns],
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    for &interns in universes {
        let types = &interns.types;
        let local_cells: BTreeSet<TypeId> = types
            .iter()
            .filter(|d| is_unsafe_cell_descriptor(d, interns))
            .map(|d| d.id)
            .collect();
        for (&ty, &expected) in candidates {
            if disqualified.contains(&ty) {
                continue;
            }
            let Some(local_desc) = types.get(ty) else {
                continue;
            };
            let local_ok = !types.crosses_transparent_union(ty)
                && !types.crosses_transparent_union(expected.elem_ty)
                && value::size_of(types, ty) == Some(8 * expected.len as u64)
                && classify_flat_i64_array(local_desc, &|t| types.get(t), &local_cells)
                    == Some(expected);
            if !local_ok {
                disqualified.insert(ty);
            }
        }
    }
}

fn disqualify_inline_contained(
    root: TypeId,
    local_table: Option<&TypeTable>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    if !candidate_bearing.contains(&root) {
        return;
    }
    let mut stack = vec![root];
    let mut seen = BTreeSet::new();
    while let Some(ty) = stack.pop() {
        if !candidate_bearing.contains(&ty) || !seen.insert(ty) {
            continue;
        }
        if candidates.contains_key(&ty) {
            disqualified.insert(ty);
        }
        let peeled = local_table
            .map(|t| t.peeled(ty))
            .unwrap_or_else(|| peel_global(ty, global));
        if peeled != ty && candidates.contains_key(&peeled) {
            disqualified.insert(peeled);
        }
        let desc = match local_table {
            Some(lt) => lookup_desc(peeled, lt, global),
            None => global.get(&peeled),
        };
        let Some(desc) = desc else {
            continue;
        };
        if let Some(inner) = desc.js.transparent {
            stack.push(inner.ty);
        }
        if let Some(tail) = desc.js.unsized_tail {
            stack.push(tail.ty);
        }
        match &desc.kind {
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element) => {
                stack.push(*element);
            }
            TypeKind::Tuple(elems) => {
                stack.extend(elems.iter().copied());
            }
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    stack.extend(fields.iter().map(|f| f.ty));
                }
                AdtKind::Enum { variants, .. } => {
                    for variant in variants {
                        stack.extend(variant.fields.iter().map(|f| f.ty));
                    }
                }
                AdtKind::Opaque => {}
            },
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|sl| sl.ty));
            }
            TypeKind::Bool
            | TypeKind::Char
            | TypeKind::Integer { .. }
            | TypeKind::Float(_)
            | TypeKind::Str
            | TypeKind::Never
            | TypeKind::Reference { .. }
            | TypeKind::RawPointer { .. }
            | TypeKind::Opaque
            | TypeKind::FnDef { .. }
            | TypeKind::FnPtr { .. }
            | TypeKind::Dynamic { .. }
            | TypeKind::Foreign(_) => {}
        }
    }
}

fn disqualify_direct_or_array_elem(
    ty: TypeId,
    local_table: Option<&TypeTable>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    if !candidate_bearing.contains(&ty) {
        return;
    }
    let mut cur = ty;
    let mut guard = TypeCycleGuard::default();
    while guard.insert(cur) {
        let peeled = local_table
            .map(|t| t.peeled(cur))
            .unwrap_or_else(|| peel_global(cur, global));
        if candidates.contains_key(&cur) {
            disqualified.insert(cur);
        }
        if candidates.contains_key(&peeled) {
            disqualified.insert(peeled);
        }
        let desc = match local_table {
            Some(lt) => lookup_desc(peeled, lt, global),
            None => global.get(&peeled),
        };
        match desc.map(|d| &d.kind) {
            Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. }) => {
                cur = *el;
            }
            _ => break,
        }
    }
}

fn audit_descriptor_disqualifiers(
    global: &BTreeMap<TypeId, TypeDescriptor>,
    unsafe_cells: &BTreeSet<TypeId>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    for desc in global.values() {
        if !candidate_bearing.contains(&desc.id) {
            continue;
        }
        // Any candidate appearing inside a `Union` (including `MaybeUninit<[u64; N]>`) or behind
        // a `transparent` union cannot use interleaved `Int32Array(2 * N)`.
        if desc.js.crosses_transparent_union
            || matches!(
                desc.kind,
                TypeKind::Adt {
                    kind: AdtKind::Union { .. },
                    ..
                }
            )
            || unsafe_cells.contains(&desc.id)
        {
            disqualify_inline_contained(
                desc.id,
                None,
                global,
                candidates,
                candidate_bearing,
                disqualified,
            );
        }
        // Any candidate behind a raw pointer (`*const [u64; N]`, `*mut [u64; N]`, `*const [[u64; N]]`)
        // or `PointerForm::Slot` reference is disqualified.
        match desc.kind {
            TypeKind::RawPointer { pointee, .. } => {
                disqualify_direct_or_array_elem(
                    pointee,
                    None,
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
            }
            TypeKind::Reference { pointee, .. }
                if desc.js.pointer_form == Some(PointerForm::Slot) =>
            {
                disqualify_direct_or_array_elem(
                    pointee,
                    None,
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
            }
            _ => {}
        }
    }
}

struct FuncUseInfo {
    val_uses: Vec<Vec<(RBlockId, usize)>>,
    term_used: Vec<bool>,
    term_blocks: Vec<Vec<RBlockId>>,
    cell_ops: Vec<Vec<(RBlockId, usize)>>,
    incoming_edges: Vec<Vec<RBlockId>>,
}

impl FuncUseInfo {
    fn build(func: &Func) -> Self {
        let mut val_uses: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); func.values.len()];
        let mut term_used = vec![false; func.values.len()];
        let mut term_blocks: Vec<Vec<RBlockId>> = vec![Vec::new(); func.values.len()];
        let mut cell_ops: Vec<Vec<(RBlockId, usize)>> = vec![Vec::new(); func.cells.len()];
        let mut incoming_edges: Vec<Vec<RBlockId>> = vec![Vec::new(); func.blocks.len()];
        for (bi, block) in func.blocks.iter_enumerated() {
            block.term.for_each_use(|u| {
                let idx = u.0 as usize;
                if let Some(slot) = term_used.get_mut(idx) {
                    *slot = true;
                }
                if let Some(list) = term_blocks.get_mut(idx) {
                    if list.last().copied() != Some(bi) {
                        list.push(bi);
                    }
                }
            });
            block.term.for_each_succ(|succ| {
                if let Some(preds) = incoming_edges.get_mut(succ.0 as usize) {
                    if !preds.contains(&bi) {
                        preds.push(bi);
                    }
                }
            });
            for (oi, op) in block.all_ops().enumerate() {
                op.kind.for_each_use(|u| {
                    if let Some(list) = val_uses.get_mut(u.0 as usize) {
                        if list.last().copied() != Some((bi, oi)) {
                            list.push((bi, oi));
                        }
                    }
                });
                match &op.kind {
                    OpKind::CellAlloc(c)
                    | OpKind::CellLoad(c)
                    | OpKind::CellStore { cell: c, .. }
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::Drop {
                        root: Root::Cell(c),
                        ..
                    } => {
                        if let Some(list) = cell_ops.get_mut(c.0 as usize) {
                            if list.last().copied() != Some((bi, oi)) {
                                list.push((bi, oi));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Self {
            val_uses,
            term_used,
            term_blocks,
            cell_ops,
            incoming_edges,
        }
    }
}

#[derive(Default)]
struct FuncAuditDelta {
    disqualified: BTreeSet<TypeId>,
    escape_roots: Vec<(TypeId, TypeEscapeFlags)>,
    debug_reasons: Vec<(TypeId, &'static str)>,
}

fn record_debug_rejects(
    before: &BTreeSet<TypeId>,
    after: &BTreeSet<TypeId>,
    reason: &'static str,
    out: &mut Vec<(TypeId, &'static str)>,
) {
    for &ty in after.difference(before) {
        out.push((ty, reason));
    }
}

fn const_tree_has_static_or_dyn(root: &ConstTree) -> bool {
    let mut stack = vec![root];
    while let Some(tree) = stack.pop() {
        match tree {
            ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. }
            | ConstTree::Global { .. }
            | ConstTree::Dyn { .. } => return true,
            ConstTree::Reference(inner) => stack.push(inner),
            ConstTree::Aggregate(subs)
            | ConstTree::Variant { fields: subs, .. }
            | ConstTree::Slice(subs)
            | ConstTree::ConstSlot { elements: subs, .. } => {
                stack.extend(subs.iter());
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. } => {}
        }
    }
    false
}

#[expect(
    clippy::too_many_arguments,
    reason = "whole-program item audit threads immutable plan tables and mutable audit accumulators explicitly"
)]
fn audit_live_items<F: Borrow<Func>, V>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<F, Decline>>,
    repr_bodies: &BTreeMap<JsName, V>,
    live: &BTreeSet<JsName>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    boundary_audit: &mut TypeEscapeAudit,
    disqualified: &mut BTreeSet<TypeId>,
    debug: bool,
) {
    let mut fn_items: Vec<(&JsName, &Func, &Interns)> = Vec::new();
    for name in live {
        let Some(item) = table.get(name) else {
            continue;
        };
        if repr_bodies.contains_key(name) {
            continue;
        }
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        match item.kind {
            ItemKind::Static => {
                if let Some(static_body) = item.jir.body().and_then(Body::as_static) {
                    let before_static = debug.then(|| disqualified.clone());
                    if static_body.mutable {
                        disqualify_inline_contained(
                            static_body.ty,
                            Some(&interns.types),
                            global,
                            candidates,
                            candidate_bearing,
                            disqualified,
                        );
                    }
                    let mut static_escapes = Vec::new();
                    audit_const_tree(
                        &static_body.init,
                        static_body.ty,
                        interns,
                        table,
                        global,
                        candidates,
                        candidate_bearing,
                        &mut static_escapes,
                        disqualified,
                    );
                    if let Some(before) = before_static {
                        for &ty in disqualified.difference(&before) {
                            if candidates.contains_key(&ty) {
                                eprintln!(
                                    "[flat_i64_array] REJECT {ty:?}: static {} (mutable={})",
                                    name.as_str(),
                                    static_body.mutable,
                                );
                            }
                        }
                    }
                    for (ty, flags) in static_escapes {
                        boundary_audit.mark_closure(ty, flags, interns, global);
                    }
                }
            }
            ItemKind::Fn => {
                let Some(Ok(func)) = funcs.get(name) else {
                    continue;
                };
                fn_items.push((name, func.borrow(), interns));
            }
            _ => {}
        }
    }

    let deltas = crate::par::map(&fn_items, |&(_, func, interns)| {
        audit_live_func(
            func,
            interns,
            table,
            global,
            candidates,
            candidate_bearing,
            debug,
        )
    });
    for ((name, _, interns), delta) in fn_items.iter().zip(deltas) {
        if debug {
            for (ty, reason) in &delta.debug_reasons {
                if candidates.contains_key(ty) && !disqualified.contains(ty) {
                    eprintln!(
                        "[flat_i64_array] REJECT {ty:?}: {reason} in {}",
                        name.as_str(),
                    );
                }
            }
        }
        disqualified.extend(delta.disqualified);
        for (ty, flags) in delta.escape_roots {
            boundary_audit.mark_closure(ty, flags, interns, global);
        }
    }
}

fn audit_live_func(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    debug: bool,
) -> FuncAuditDelta {
    let mut delta = FuncAuditDelta::default();
    let types = &interns.types;
    let mut touches_candidate = false;

    // Check function signature, values, and cells for raw pointers / Slot refs to candidates,
    // while determining whether the function references any candidate-bearing type at all.
    for &ty in func
        .sig
        .arguments
        .iter()
        .chain(std::iter::once(&func.sig.result))
        .chain(func.values.iter().map(|v| &v.ty))
        .chain(func.cells.iter().map(|c| &c.ty))
    {
        if !candidate_bearing.contains(&ty) {
            continue;
        }
        touches_candidate = true;
        let peeled = types.peeled(ty);
        if let Some(desc) = lookup_desc(peeled, types, global) {
            let before = debug.then(|| delta.disqualified.clone());
            match desc.kind {
                TypeKind::RawPointer { pointee, .. } => {
                    disqualify_direct_or_array_elem(
                        pointee,
                        Some(types),
                        global,
                        candidates,
                        candidate_bearing,
                        &mut delta.disqualified,
                    );
                    if let Some(b) = before {
                        record_debug_rejects(
                            &b,
                            &delta.disqualified,
                            "raw pointer type in fn",
                            &mut delta.debug_reasons,
                        );
                    }
                }
                TypeKind::Reference { pointee, .. }
                    if desc.js.pointer_form == Some(PointerForm::Slot) =>
                {
                    disqualify_direct_or_array_elem(
                        pointee,
                        Some(types),
                        global,
                        candidates,
                        candidate_bearing,
                        &mut delta.disqualified,
                    );
                    if let Some(b) = before {
                        record_debug_rejects(
                            &b,
                            &delta.disqualified,
                            "PointerForm::Slot reference type in fn",
                            &mut delta.debug_reasons,
                        );
                    }
                }
                _ => {}
            }
        }
    }

    if !touches_candidate {
        let needs_cfg_scan = func.blocks.iter().any(|block| {
            block.all_ops().any(|op| match &op.kind {
                OpKind::Const(tree) => const_tree_has_static_or_dyn(tree),
                OpKind::Intrinsic {
                    name,
                    types: itypes,
                    ..
                } => {
                    !interns.str(*name).is_some_and(is_safe_non_memory_intrinsic)
                        && itypes.iter().any(|t| candidate_bearing.contains(t))
                }
                _ => false,
            })
        });
        if !needs_cfg_scan {
            return delta;
        }
    }

    let mut uses: Option<FuncUseInfo> = None;
    for block_id in reachable_blocks(func, types) {
        let Some(block) = func.blocks.get(block_id) else {
            continue;
        };
        for op in block.all_ops() {
            let before = debug.then(|| delta.disqualified.clone());
            audit_func_op(
                func,
                block_id,
                op,
                &mut uses,
                interns,
                table,
                global,
                candidates,
                candidate_bearing,
                &mut delta,
            );
            if let Some(b) = before {
                if delta.disqualified.len() > b.len() {
                    let reason = match &op.kind {
                        OpKind::Const(_) => "ConstTree op",
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            ..
                        } => "Cast(PointerCoercion)",
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            ..
                        } => "Cast(Transmute)",
                        OpKind::Cast { .. } => "Cast op",
                        OpKind::BorrowView { .. } => "BorrowView op",
                        OpKind::RawView { .. } => "RawView op",
                        OpKind::SliceView { .. } => "SliceView op",
                        OpKind::Binary {
                            op: BinaryOp::Offset,
                            ..
                        } => "Binary(Offset)",
                        OpKind::Field { .. } => "Field op",
                        OpKind::SetField { .. } => "SetField op",
                        OpKind::Drop { .. } => "Drop op",
                        OpKind::Intrinsic { .. } => "Intrinsic op",
                        _ => "op",
                    };
                    record_debug_rejects(&b, &delta.disqualified, reason, &mut delta.debug_reasons);
                }
            }
        }
    }
    delta
}

#[expect(
    clippy::too_many_arguments,
    reason = "per-op audit helper takes immutable function/plan context and mutable audit accumulators"
)]
fn audit_func_op(
    func: &Func,
    block_id: RBlockId,
    op: &Op,
    uses: &mut Option<FuncUseInfo>,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    delta: &mut FuncAuditDelta,
) {
    let types = &interns.types;
    let disqualified = &mut delta.disqualified;
    match &op.kind {
        OpKind::Const(tree) => {
            if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                if candidate_bearing.contains(&res_ty) || const_tree_has_static_or_dyn(tree) {
                    audit_const_tree(
                        tree,
                        res_ty,
                        interns,
                        table,
                        global,
                        candidates,
                        candidate_bearing,
                        &mut delta.escape_roots,
                        disqualified,
                    );
                }
            }
        }
        OpKind::Cast { kind, from, to, .. } => {
            if candidate_bearing.contains(from) || candidate_bearing.contains(to) {
                audit_cast_op(
                    func,
                    op,
                    *kind,
                    *from,
                    *to,
                    uses,
                    interns,
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
            }
        }
        OpKind::BorrowView { root, path, .. } => {
            if func
                .root_ty(*root)
                .is_some_and(|rt| candidate_bearing.contains(&rt))
            {
                audit_borrow_view_op(
                    func,
                    block_id,
                    op,
                    *root,
                    path,
                    uses,
                    interns,
                    global,
                    candidates,
                    disqualified,
                );
            }
        }
        OpKind::RawView { root, path, .. } => {
            let touches = op
                .result
                .and_then(|r| func.ty(r))
                .is_some_and(|rt| candidate_bearing.contains(&rt))
                || func
                    .root_ty(*root)
                    .is_some_and(|rt| candidate_bearing.contains(&rt));
            if touches {
                audit_raw_view_op(
                    func,
                    op,
                    *root,
                    path,
                    types,
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
            }
        }
        OpKind::SliceView { ptr, .. } => {
            if let Some(ptr_ty) = func.ty(*ptr) {
                if candidate_bearing.contains(&ptr_ty) {
                    let p = value::pointee_of(types, ptr_ty).unwrap_or(ptr_ty);
                    disqualify_inline_contained(
                        p,
                        Some(types),
                        global,
                        candidates,
                        candidate_bearing,
                        disqualified,
                    );
                }
            }
            if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                if candidate_bearing.contains(&res_ty) {
                    let p = value::pointee_of(types, res_ty).unwrap_or(res_ty);
                    disqualify_inline_contained(
                        p,
                        Some(types),
                        global,
                        candidates,
                        candidate_bearing,
                        disqualified,
                    );
                }
            }
        }
        OpKind::Binary {
            op: BinaryOp::Offset,
            l,
            ty,
            ..
        } => {
            for t in [Some(*ty), func.ty(*l), op.result.and_then(|r| func.ty(r))]
                .into_iter()
                .flatten()
            {
                if candidate_bearing.contains(&t) {
                    let p = value::pointee_of(types, t).unwrap_or(t);
                    disqualify_direct_or_array_elem(
                        p,
                        Some(types),
                        global,
                        candidates,
                        candidate_bearing,
                        disqualified,
                    );
                }
            }
        }
        OpKind::Field { base, field, .. } => {
            if let Some(base_ty) = func.ty(*base) {
                let peeled = types.peeled(base_ty);
                if candidates.contains_key(&peeled)
                    && !types
                        .field(base_ty, None, *field)
                        .is_some_and(|f| f.key == FieldKey::Transparent)
                {
                    disqualified.insert(peeled);
                }
            }
        }
        OpKind::SetField { base, .. } => {
            if let Some(base_ty) = func.ty(*base) {
                let peeled = types.peeled(base_ty);
                if candidates.contains_key(&peeled) {
                    disqualified.insert(peeled);
                }
            }
        }
        OpKind::Drop { root, path, glue } => {
            if !matches!(glue, DropGlue::None)
                && func
                    .root_ty(*root)
                    .is_some_and(|rt| candidate_bearing.contains(&rt))
            {
                audit_drop_op(func, *root, path, types, global, candidates, disqualified);
            }
        }
        OpKind::Intrinsic {
            name,
            types: itypes,
            args,
            ..
        } => {
            audit_intrinsic_op(
                func,
                op,
                interns.str(*name),
                itypes,
                args,
                types,
                global,
                candidates,
                candidate_bearing,
                disqualified,
            );
        }
        OpKind::Call {
            callee,
            args,
            semantic,
            ..
        } => {
            let crosses_host = semantic.is_host()
                || matches!(callee, RCallee::Runtime { .. })
                || matches!(
                    callee,
                    RCallee::Foreign { symbol, .. }
                        if !interns.str(*symbol).is_some_and(is_raw_alloc_symbol)
                );
            if crosses_host {
                for &arg in args {
                    if let Some(ty) = func.ty(arg) {
                        if candidate_bearing.contains(&ty) {
                            delta
                                .escape_roots
                                .push((ty, TypeEscapeFlags::HOST_BOUNDARY));
                        }
                    }
                }
                if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                    if candidate_bearing.contains(&res_ty) {
                        delta
                            .escape_roots
                            .push((res_ty, TypeEscapeFlags::HOST_BOUNDARY));
                    }
                }
            }
        }
        OpKind::Host { args, .. } => {
            for &arg in args {
                if let Some(ty) = func.ty(arg) {
                    if candidate_bearing.contains(&ty) {
                        delta
                            .escape_roots
                            .push((ty, TypeEscapeFlags::HOST_BOUNDARY));
                    }
                }
            }
            if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
                if candidate_bearing.contains(&res_ty) {
                    delta
                        .escape_roots
                        .push((res_ty, TypeEscapeFlags::HOST_BOUNDARY));
                }
            }
        }
        _ => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "cast audit helper checks PointerCoercion local read-only slice exception and reinterpreting casts"
)]
fn audit_cast_op(
    func: &Func,
    op: &Op,
    kind: CastKind,
    from: TypeId,
    to: TypeId,
    uses: &mut Option<FuncUseInfo>,
    interns: &Interns,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let types = &interns.types;
    match kind {
        CastKind::Subtype
        | CastKind::IntToInt
        | CastKind::FloatToInt
        | CastKind::FloatToFloat
        | CastKind::IntToFloat
        | CastKind::FnPtrToPtr
        | CastKind::DynUpcast { .. } => {}
        CastKind::PointerCoercion => {
            let from_p = types.peeled(from);
            let to_p = types.peeled(to);
            let (Some(from_desc), Some(to_desc)) = (
                lookup_desc(from_p, types, global),
                lookup_desc(to_p, types, global),
            ) else {
                disqualify_inline_contained(
                    from,
                    Some(types),
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
                disqualify_inline_contained(
                    to,
                    Some(types),
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
                return;
            };
            if let (
                TypeKind::Reference { pointee: fp, .. },
                TypeKind::Reference {
                    pointee: tp,
                    mutable: to_mut,
                },
            ) = (&from_desc.kind, &to_desc.kind)
            {
                let fp_p = types.peeled(*fp);
                let tp_p = types.peeled(*tp);
                // Safe `&mut T -> &T` mutability coercion on identical pointee.
                if fp_p == tp_p {
                    return;
                }
                // Safe `&[u64; N] -> &[u64]` coercion when consumed strictly by local read-only
                // slice operations (or `PtrMetadata`-only when mutable).
                if let Some(&info) = candidates.get(&fp_p) {
                    let is_matching_slice = matches!(
                        lookup_desc(tp_p, types, global).map(|d| &d.kind),
                        Some(TypeKind::Slice(el)) if types.peeled(*el) == info.elem_ty
                    );
                    if is_matching_slice {
                        let uses_info = uses.get_or_insert_with(|| FuncUseInfo::build(func));
                        let ok = if *to_mut {
                            op.result.is_some_and(|r| {
                                value_used_only_by_ptr_metadata(func, uses_info, interns, r)
                            })
                        } else {
                            let src_v = match op.kind {
                                OpKind::Cast { v, .. } => Some(v),
                                _ => None,
                            };
                            op.result.zip(src_v).is_some_and(|(r, src)| {
                                value_used_only_by_local_readonly_slice_ops(
                                    func, uses_info, types, interns, global, src, r, info,
                                )
                            })
                        };
                        if ok {
                            return;
                        }
                    }
                    disqualified.insert(fp_p);
                    return;
                }
                // Unsizing to `dyn Trait` or unsized-tail DST struct: disqualify inline candidates.
                if let Some(tp_desc) = lookup_desc(tp_p, types, global) {
                    if matches!(tp_desc.kind, TypeKind::Dynamic { .. })
                        || !tp_desc.layout.is_sized()
                        || tp_desc.js.unsized_tail.is_some()
                    {
                        disqualify_inline_contained(
                            fp_p,
                            Some(types),
                            global,
                            candidates,
                            candidate_bearing,
                            disqualified,
                        );
                    }
                }
                return;
            }
            // Any other pointer coercion (e.g. ref-to-raw, raw array-to-slice, closure-to-fn):
            for t in [
                from,
                to,
                value::pointee_of(types, from).unwrap_or(from),
                value::pointee_of(types, to).unwrap_or(to),
            ] {
                disqualify_inline_contained(
                    t,
                    Some(types),
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
            }
        }
        CastKind::PtrToPtr => {
            let fp = value::pointee_of(types, from).or_else(|| peel_ptr_pointee(types, from));
            let tp = value::pointee_of(types, to).or_else(|| peel_ptr_pointee(types, to));
            match (fp, tp) {
                (Some(a), Some(b)) if types.peeled(a) == types.peeled(b) => {
                    // Same-pointee mutability cast (e.g. `*mut S -> *const S`): only disqualify
                    // if the pointee itself is a candidate array.
                    disqualify_direct_or_array_elem(
                        a,
                        Some(types),
                        global,
                        candidates,
                        candidate_bearing,
                        disqualified,
                    );
                }
                _ => {
                    for t in [from, to].into_iter().chain(fp).chain(tp) {
                        disqualify_inline_contained(
                            t,
                            Some(types),
                            global,
                            candidates,
                            candidate_bearing,
                            disqualified,
                        );
                    }
                }
            }
        }
        CastKind::Transmute => {
            let to_peeled = types.peeled(to);
            if !types.crosses_transparent_union(to) {
                if let Some(&info) = candidates.get(&to_peeled) {
                    if is_maybe_uninit_array_of_global(types, global, from, info) {
                        return;
                    }
                }
            }
            let fp = value::pointee_of(types, from).or_else(|| peel_ptr_pointee(types, from));
            let tp = value::pointee_of(types, to).or_else(|| peel_ptr_pointee(types, to));
            for t in [from, to].into_iter().chain(fp).chain(tp) {
                disqualify_inline_contained(
                    t,
                    Some(types),
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
            }
        }
        CastKind::PointerExposeProvenance | CastKind::PointerWithExposedProvenance => {
            let fp = value::pointee_of(types, from).or_else(|| peel_ptr_pointee(types, from));
            let tp = value::pointee_of(types, to).or_else(|| peel_ptr_pointee(types, to));
            for t in [from, to].into_iter().chain(fp).chain(tp) {
                disqualify_inline_contained(
                    t,
                    Some(types),
                    global,
                    candidates,
                    candidate_bearing,
                    disqualified,
                );
            }
        }
    }
}

/// Returns `true` iff `root` (and any transitive `Copy`/`Move`/`Cast(Subtype)` alias) is consumed
/// strictly by `UnaryOp::PtrMetadata`, `Intrinsic("ptr_metadata")`, or `Drop::None`.
fn value_used_only_by_ptr_metadata(
    func: &Func,
    uses: &FuncUseInfo,
    interns: &Interns,
    root: ValueId,
) -> bool {
    let mut queue = vec![root];
    let mut seen = BTreeSet::new();
    seen.insert(root);
    while let Some(v) = queue.pop() {
        if uses.term_used.get(v.0 as usize).copied().unwrap_or(true) {
            return false;
        }
        let Some(use_list) = uses.val_uses.get(v.0 as usize) else {
            return false;
        };
        for &(bi, oi) in use_list {
            let Some(uop) = func.blocks.get(bi).and_then(|b| b.op(oi)) else {
                return false;
            };
            match &uop.kind {
                OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: uv,
                    ..
                } if *uv == v => {}
                OpKind::Intrinsic { name, args, .. }
                    if args.as_slice() == [v] && interns.str(*name) == Some("ptr_metadata") => {}
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == v && path.is_empty() => {}
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } if *src == v => {
                    let Some(res) = uop.result else {
                        return false;
                    };
                    if seen.insert(res) {
                        queue.push(res);
                    }
                }
                _ => return false,
            }
        }
    }
    true
}

const MAX_SLICE_WRAPPER_DEPTH: usize = 4;

#[derive(Clone, Debug, Eq, PartialEq)]
enum LocalReadOnlySliceRole {
    /// Immutable slice reference / raw slice pointer / transparent wrapper (`&[T]`, `*const [T]`,
    /// `NonNull<[T]>`).
    Slice,
    /// Base element-0 pointer (`*const T`, `*mut T`, `NonNull<T>`) derived from the slice.
    BaseElemPtr,
    /// Indexed/offset element pointer (`&T`, `*const T`, `*mut T`, `NonNull<T>`) feeding read-only
    /// `Deref` / `read_via_copy` / pointer arithmetic / same-slice comparisons.
    OffsetElemPtr,
    /// Non-escaping multi-field struct/tuple holding tracked slice/pointer values in the mapped
    /// field indices (e.g. `slice::Iter`, `Zip`, `Enumerate`).
    Wrapper(BTreeMap<u32, LocalReadOnlySliceRole>),
    /// Reference to a non-escaping `Wrapper` (e.g. `&mut Iter`, `&mut Zip`).
    WrapperRef(BTreeMap<u32, LocalReadOnlySliceRole>),
    /// Slot reference to a tracked `BaseElemPtr`/`OffsetElemPtr` field inside a `Wrapper` or cell.
    ElemPtrFieldRef,
    /// Reference to a tracked `Slice` field inside a `Wrapper` or cell.
    SliceFieldRef,
}

impl LocalReadOnlySliceRole {
    fn is_elem_ptr(&self) -> bool {
        matches!(self, Self::BaseElemPtr | Self::OffsetElemPtr)
    }

    fn wrapper_depth(&self) -> usize {
        match self {
            Self::Wrapper(fields) | Self::WrapperRef(fields) => {
                1 + fields.values().map(Self::wrapper_depth).max().unwrap_or(0)
            }
            _ => 0,
        }
    }

    fn promote_for_wrapper_or_phi(&self) -> Self {
        match self {
            Self::BaseElemPtr => Self::OffsetElemPtr,
            Self::Wrapper(fields) => Self::Wrapper(
                fields
                    .iter()
                    .map(|(&k, r)| (k, r.promote_for_wrapper_or_phi()))
                    .collect(),
            ),
            Self::WrapperRef(fields) => Self::WrapperRef(
                fields
                    .iter()
                    .map(|(&k, r)| (k, r.promote_for_wrapper_or_phi()))
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    fn merge(&self, incoming: &Self) -> Option<(Self, bool)> {
        if self == incoming {
            return Some((self.clone(), false));
        }
        match (self, incoming) {
            (Self::BaseElemPtr, Self::OffsetElemPtr) => Some((Self::OffsetElemPtr, true)),
            (Self::OffsetElemPtr, Self::BaseElemPtr) => Some((Self::OffsetElemPtr, false)),
            (Self::Wrapper(a), Self::Wrapper(b)) => {
                let (merged, changed) = merge_role_maps(a, b)?;
                Some((Self::Wrapper(merged), changed))
            }
            (Self::WrapperRef(a), Self::WrapperRef(b)) => {
                let (merged, changed) = merge_role_maps(a, b)?;
                Some((Self::WrapperRef(merged), changed))
            }
            _ => None,
        }
    }

    fn compatible_exact(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Slice, Self::Slice)
            | (Self::BaseElemPtr | Self::OffsetElemPtr, Self::BaseElemPtr | Self::OffsetElemPtr)
            | (Self::ElemPtrFieldRef, Self::ElemPtrFieldRef)
            | (Self::SliceFieldRef, Self::SliceFieldRef) => true,
            (Self::Wrapper(a), Self::Wrapper(b)) | (Self::WrapperRef(a), Self::WrapperRef(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .all(|(k, ra)| b.get(k).is_some_and(|rb| ra.compatible_exact(rb)))
            }
            _ => false,
        }
    }
}

fn merge_role_maps(
    existing: &BTreeMap<u32, LocalReadOnlySliceRole>,
    incoming: &BTreeMap<u32, LocalReadOnlySliceRole>,
) -> Option<(BTreeMap<u32, LocalReadOnlySliceRole>, bool)> {
    let mut out = existing.clone();
    let mut changed = false;
    for (&k, inc) in incoming {
        match out.get(&k) {
            Some(cur) => {
                let (merged, c) = cur.merge(inc)?;
                if c {
                    out.insert(k, merged);
                    changed = true;
                }
            }
            None => {
                out.insert(k, inc.promote_for_wrapper_or_phi());
                changed = true;
            }
        }
    }
    Some((out, changed))
}

fn is_mut_ref_ty(types: &TypeTable, global: &BTreeMap<TypeId, TypeDescriptor>, ty: TypeId) -> bool {
    matches!(
        lookup_desc(types.peeled(ty), types, global).map(|d| &d.kind),
        Some(TypeKind::Reference { mutable: true, .. })
    )
}

fn is_bool_ty(types: &TypeTable, global: &BTreeMap<TypeId, TypeDescriptor>, ty: TypeId) -> bool {
    matches!(
        lookup_desc(types.peeled(ty), types, global).map(|d| &d.kind),
        Some(TypeKind::Bool)
    )
}

fn is_multi_field_wrapper_ty(
    types: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    ty: TypeId,
) -> bool {
    if types.crosses_transparent_union(ty) || types.transparent_field(ty).is_some() {
        return false;
    }
    let Some(desc) = lookup_desc(types.peeled(ty), types, global) else {
        return false;
    };
    desc.js.is_indirect
        && !desc.layout.is_zst()
        && matches!(
            desc.kind,
            TypeKind::Adt {
                kind: AdtKind::Struct { .. },
                ..
            } | TypeKind::Tuple(_)
        )
}

fn is_scalar_slot_field_ref_ty(
    types: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    ty: TypeId,
) -> bool {
    let Some(desc) = lookup_desc(types.peeled(ty), types, global) else {
        return false;
    };
    let TypeKind::Reference { pointee, .. } = desc.kind else {
        return false;
    };
    if types.crosses_transparent_union(pointee) {
        return false;
    }
    let Some(pt_desc) = lookup_desc(types.peeled(pointee), types, global) else {
        return false;
    };
    !pt_desc.js.is_indirect && !pt_desc.js.needs_clone && !pt_desc.layout.is_zst()
}

fn ptr_pointee_peeled(
    types: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    ty: TypeId,
) -> Option<TypeId> {
    let peeled = types.peeled(ty);
    let pointee = match lookup_desc(peeled, types, global)?.kind {
        TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => pointee,
        _ => return None,
    };
    if types.crosses_transparent_union(pointee) {
        return None;
    }
    Some(types.peeled(pointee))
}

fn is_transparent_wrap(
    func: &Func,
    types: &TypeTable,
    ty: TypeId,
    fields: &[ValueId],
    v: ValueId,
) -> bool {
    if types.crosses_transparent_union(ty) {
        return false;
    }
    let Some(tf) = types.transparent_field(ty) else {
        return false;
    };
    let tf_idx = tf.field as usize;
    fields.get(tf_idx) == Some(&v)
        && fields
            .iter()
            .enumerate()
            .all(|(i, &f)| i == tf_idx || (f != v && types.is_zst(func.values[f].ty)))
}

fn is_transparent_extract(
    func: &Func,
    types: &TypeTable,
    base: ValueId,
    variant: Option<u32>,
    field: u32,
) -> bool {
    if variant.is_some() {
        return false;
    }
    let base_ty = func.values[base].ty;
    !types.crosses_transparent_union(base_ty)
        && types
            .transparent_field(base_ty)
            .is_some_and(|tf| tf.field == field)
}

fn is_transparent_field_on_ty(types: &TypeTable, ty: TypeId, field: u32) -> bool {
    !types.crosses_transparent_union(ty)
        && types
            .transparent_field(ty)
            .is_some_and(|tf| tf.field == field)
}

fn is_pure_flat_ref_source(func: &Func, mut v: ValueId) -> bool {
    for _ in 0..8 {
        let mut found = None;
        for block in &func.blocks {
            for op in block.all_ops() {
                if op.result == Some(v) {
                    found = Some(&op.kind);
                    break;
                }
            }
            if found.is_some() {
                break;
            }
        }
        let Some(kind) = found else {
            // Block/entry parameters are always pure local bindings.
            return true;
        };
        match kind {
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Field { .. }
            | OpKind::BorrowView { .. }
            | OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PointerCoercion,
                ..
            } => return true,
            OpKind::Deref(inner) => v = *inner,
            _ => return false,
        }
    }
    false
}

enum SliceStepOutcome {
    Accepted,
    Unhandled,
    Rejected,
}

struct LocalReadOnlySliceAudit<'a> {
    func: &'a Func,
    uses: &'a FuncUseInfo,
    types: &'a TypeTable,
    interns: &'a Interns,
    global: &'a BTreeMap<TypeId, TypeDescriptor>,
    info: FlatI64ArrayInfo,
    roles: BTreeMap<ValueId, LocalReadOnlySliceRole>,
    cell_roles: BTreeMap<CellId, LocalReadOnlySliceRole>,
    queue: Vec<ValueId>,
    cell_queue: Vec<CellId>,
    pending_ptr_diffs: Vec<(ValueId, ValueId)>,
    pending_ptr_cmps: Vec<(ValueId, ValueId)>,
    pending_field_writes: Vec<(ValueId, u32, ValueId)>,
    pending_store_through_writes: Vec<(ValueId, ValueId)>,
    pending_cell_stores: Vec<(CellId, ValueId)>,
    pending_phis: Vec<(RBlockId, usize, ValueId)>,
    has_elem_access: bool,
}

impl<'a> LocalReadOnlySliceAudit<'a> {
    fn record(&mut self, res: ValueId, next_role: LocalReadOnlySliceRole) -> bool {
        match self.roles.get(&res) {
            Some(existing) => {
                let Some((merged, changed)) = existing.merge(&next_role) else {
                    return false;
                };
                if changed {
                    self.roles.insert(res, merged);
                    self.queue.push(res);
                }
                true
            }
            None => {
                self.roles.insert(res, next_role);
                self.queue.push(res);
                true
            }
        }
    }

    fn record_cell(&mut self, cell: CellId, next_role: LocalReadOnlySliceRole) -> bool {
        let promoted = next_role.promote_for_wrapper_or_phi();
        match self.cell_roles.get(&cell) {
            Some(existing) => {
                let Some((merged, changed)) = existing.merge(&promoted) else {
                    return false;
                };
                if changed {
                    self.cell_roles.insert(cell, merged);
                    self.cell_queue.push(cell);
                }
                true
            }
            None => {
                self.cell_roles.insert(cell, promoted);
                self.cell_queue.push(cell);
                true
            }
        }
    }

    fn step_common(
        &mut self,
        v: ValueId,
        role: &LocalReadOnlySliceRole,
        uop: &Op,
    ) -> SliceStepOutcome {
        match &uop.kind {
            OpKind::Drop {
                root: Root::Value(r),
                path,
                glue: DropGlue::None,
            } if *r == v && path.is_empty() => SliceStepOutcome::Accepted,
            OpKind::Copy(src) | OpKind::Move(src) if *src == v => match uop.result {
                Some(res) if self.record(res, role.clone()) => SliceStepOutcome::Accepted,
                _ => SliceStepOutcome::Rejected,
            },
            OpKind::Aggregate {
                ty,
                variant: 0,
                active_field: None,
                fields,
            } if fields.contains(&v) => {
                if is_transparent_wrap(self.func, self.types, *ty, fields, v)
                    && !is_mut_ref_ty(self.types, self.global, *ty)
                {
                    return match uop.result {
                        Some(res) if self.record(res, role.clone()) => SliceStepOutcome::Accepted,
                        _ => SliceStepOutcome::Rejected,
                    };
                }
                if !matches!(
                    role,
                    LocalReadOnlySliceRole::ElemPtrFieldRef | LocalReadOnlySliceRole::SliceFieldRef
                ) && role.wrapper_depth() < MAX_SLICE_WRAPPER_DEPTH
                    && is_multi_field_wrapper_ty(self.types, self.global, *ty)
                {
                    let Some(res) = uop.result else {
                        return SliceStepOutcome::Rejected;
                    };
                    let elem_role = role.promote_for_wrapper_or_phi();
                    let mut map = BTreeMap::new();
                    for (idx, &fv) in fields.iter().enumerate() {
                        if fv == v {
                            map.insert(idx as u32, elem_role.clone());
                        }
                    }
                    return if self.record(res, LocalReadOnlySliceRole::Wrapper(map)) {
                        SliceStepOutcome::Accepted
                    } else {
                        SliceStepOutcome::Rejected
                    };
                }
                SliceStepOutcome::Rejected
            }
            OpKind::Field {
                base,
                variant,
                field,
            } if *base == v
                && is_transparent_extract(self.func, self.types, *base, *variant, *field) =>
            {
                match uop.result {
                    Some(res)
                        if (!matches!(
                            role,
                            LocalReadOnlySliceRole::Slice
                                | LocalReadOnlySliceRole::BaseElemPtr
                                | LocalReadOnlySliceRole::OffsetElemPtr
                        ) || !is_mut_ref_ty(
                            self.types,
                            self.global,
                            self.func.values[res].ty,
                        )) && self.record(res, role.clone()) =>
                    {
                        SliceStepOutcome::Accepted
                    }
                    _ => SliceStepOutcome::Rejected,
                }
            }
            OpKind::CellStore { cell, v: src }
                if *src == v
                    && !matches!(
                        role,
                        LocalReadOnlySliceRole::ElemPtrFieldRef
                            | LocalReadOnlySliceRole::SliceFieldRef
                    ) =>
            {
                if self.record_cell(*cell, role.clone()) {
                    self.pending_cell_stores.push((*cell, v));
                    SliceStepOutcome::Accepted
                } else {
                    SliceStepOutcome::Rejected
                }
            }
            OpKind::SetField {
                base,
                variant: None,
                field,
                v: rhs,
            } if *rhs == v && *base != v => {
                self.pending_field_writes.push((*base, *field, v));
                SliceStepOutcome::Accepted
            }
            OpKind::StoreThrough { ptr, v: rhs } if *rhs == v && *ptr != v => {
                self.pending_store_through_writes.push((*ptr, v));
                SliceStepOutcome::Accepted
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && args[1] == v
                    && args[0] != v
                    && self.interns.str(*name) == Some("write_via_move")
                    && uop
                        .result
                        .is_none_or(|r| self.types.is_zst(self.func.values[r].ty)) =>
            {
                self.pending_store_through_writes.push((args[0], v));
                SliceStepOutcome::Accepted
            }
            _ => SliceStepOutcome::Unhandled,
        }
    }

    fn step_slice_cast_target(&mut self, to: TypeId, res: Option<ValueId>) -> bool {
        let Some(res) = res else {
            return false;
        };
        if is_mut_ref_ty(self.types, self.global, to) {
            return false;
        }
        let Some(to_pt) = ptr_pointee_peeled(self.types, self.global, to) else {
            return false;
        };
        let next_role = if matches!(
            lookup_desc(to_pt, self.types, self.global).map(|d| &d.kind),
            Some(TypeKind::Slice(el)) if self.types.peeled(*el) == self.info.elem_ty
        ) {
            LocalReadOnlySliceRole::Slice
        } else if to_pt == self.info.elem_ty {
            LocalReadOnlySliceRole::BaseElemPtr
        } else {
            return false;
        };
        self.record(res, next_role)
    }

    fn step_slice_borrow_path(&mut self, root_v: Option<ValueId>, path: &[Proj], uop: &Op) -> bool {
        let Some(res) = uop.result else {
            return false;
        };
        let res_ty = self.func.values[res].ty;
        if is_mut_ref_ty(self.types, self.global, res_ty) {
            return false;
        }
        let Some(res_pt) = ptr_pointee_peeled(self.types, self.global, res_ty) else {
            return false;
        };
        match path {
            [Proj::Deref] => {
                let is_slice = matches!(
                    lookup_desc(res_pt, self.types, self.global).map(|d| &d.kind),
                    Some(TypeKind::Slice(el)) if self.types.peeled(*el) == self.info.elem_ty
                );
                is_slice && self.record(res, LocalReadOnlySliceRole::Slice)
            }
            [Proj::Deref, step] => {
                if res_pt != self.info.elem_ty {
                    return false;
                }
                let step_ok = match *step {
                    Proj::Index(idx_v) => {
                        Some(idx_v) != root_v
                            && self.types.int_repr(self.func.values[idx_v].ty) == IntRepr::Number
                    }
                    Proj::ConstantIndex {
                        offset, from_end, ..
                    } => {
                        let len = self.info.len as u64;
                        let idx = if from_end {
                            len.checked_sub(offset)
                        } else {
                            Some(offset)
                        };
                        idx.is_some_and(|k| k < len)
                    }
                    _ => false,
                };
                step_ok && self.record(res, LocalReadOnlySliceRole::OffsetElemPtr)
            }
            _ => false,
        }
    }

    fn step_slice_use(&mut self, v: ValueId, uop: &Op) -> bool {
        match &uop.kind {
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: uv,
                ..
            } if *uv == v => true,
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v] && self.interns.str(*name) == Some("ptr_metadata") =>
            {
                true
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Value(r),
                path,
                mutable: false,
            } if *r == v => self.step_slice_borrow_path(Some(v), path, uop),
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && args[0] == v
                    && args[1] != v
                    && self.interns.str(*name) == Some("slice_get_unchecked") =>
            {
                let Some(res) = uop.result else {
                    return false;
                };
                let res_ty = self.func.values[res].ty;
                self.types.int_repr(self.func.values[args[1]].ty) == IntRepr::Number
                    && !is_mut_ref_ty(self.types, self.global, res_ty)
                    && ptr_pointee_peeled(self.types, self.global, res_ty)
                        == Some(self.info.elem_ty)
                    && self.record(res, LocalReadOnlySliceRole::OffsetElemPtr)
            }
            OpKind::Cast {
                kind:
                    CastKind::Subtype
                    | CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Transmute,
                v: src,
                to,
                ..
            } if *src == v => self.step_slice_cast_target(*to, uop.result),
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v]
                    && matches!(
                        self.interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
            {
                let Some(res) = uop.result else {
                    return false;
                };
                self.step_slice_cast_target(self.func.values[res].ty, Some(res))
            }
            _ => false,
        }
    }

    fn step_elem_offset(&mut self, idx_v: ValueId, uop: &Op) -> bool {
        let Some(res) = uop.result else {
            return false;
        };
        let res_ty = self.func.values[res].ty;
        self.types.int_repr(self.func.values[idx_v].ty) == IntRepr::Number
            && !is_mut_ref_ty(self.types, self.global, res_ty)
            && ptr_pointee_peeled(self.types, self.global, res_ty) == Some(self.info.elem_ty)
            && self.record(res, LocalReadOnlySliceRole::OffsetElemPtr)
    }

    fn step_elem_use(&mut self, v: ValueId, role: &LocalReadOnlySliceRole, uop: &Op) -> bool {
        match &uop.kind {
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable: false,
            }
            | OpKind::RawView {
                root: Root::Value(r),
                path,
                mutable: false,
            } if *r == v && path.as_slice() == [Proj::Deref] => {
                let Some(res) = uop.result else {
                    return false;
                };
                let res_ty = self.func.values[res].ty;
                !is_mut_ref_ty(self.types, self.global, res_ty)
                    && ptr_pointee_peeled(self.types, self.global, res_ty)
                        == Some(self.info.elem_ty)
                    && self.record(res, role.clone())
            }
            OpKind::Cast {
                kind:
                    CastKind::Subtype
                    | CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Transmute,
                v: src,
                to,
                ..
            } if *src == v => {
                let Some(res) = uop.result else {
                    return false;
                };
                !is_mut_ref_ty(self.types, self.global, *to)
                    && ptr_pointee_peeled(self.types, self.global, *to) == Some(self.info.elem_ty)
                    && self.record(res, role.clone())
            }
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v]
                    && matches!(
                        self.interns.str(*name),
                        Some("transmute" | "transmute_unchecked")
                    ) =>
            {
                let Some(res) = uop.result else {
                    return false;
                };
                let res_ty = self.func.values[res].ty;
                !is_mut_ref_ty(self.types, self.global, res_ty)
                    && ptr_pointee_peeled(self.types, self.global, res_ty)
                        == Some(self.info.elem_ty)
                    && self.record(res, role.clone())
            }
            OpKind::Binary {
                op: BinaryOp::Offset,
                l,
                r,
                ..
            } if *l == v && *r != v => self.step_elem_offset(*r, uop),
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && args[0] == v
                    && args[1] != v
                    && matches!(self.interns.str(*name), Some("offset" | "arith_offset")) =>
            {
                self.step_elem_offset(args[1], uop)
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && (args[0] == v || args[1] == v)
                    && matches!(
                        self.interns.str(*name),
                        Some("ptr_offset_from" | "ptr_offset_from_unsigned")
                    ) =>
            {
                let Some(res) = uop.result else {
                    return false;
                };
                if self.types.int_repr(self.func.values[res].ty) != IntRepr::Number {
                    return false;
                }
                self.pending_ptr_diffs.push((args[0], args[1]));
                true
            }
            OpKind::Binary {
                op:
                    BinaryOp::Eq
                    | BinaryOp::Ne
                    | BinaryOp::Lt
                    | BinaryOp::Le
                    | BinaryOp::Gt
                    | BinaryOp::Ge,
                l,
                r,
                ..
            } if *l == v || *r == v => {
                let Some(res) = uop.result else {
                    return false;
                };
                if !is_bool_ty(self.types, self.global, self.func.values[res].ty) {
                    return false;
                }
                self.pending_ptr_cmps.push((*l, *r));
                true
            }
            OpKind::Deref(ptr) if *ptr == v => {
                let Some(res) = uop.result else {
                    return false;
                };
                if self.types.peeled(self.func.values[res].ty) != self.info.elem_ty {
                    return false;
                }
                self.has_elem_access = true;
                true
            }
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v] && self.interns.str(*name) == Some("read_via_copy") =>
            {
                let Some(res) = uop.result else {
                    return false;
                };
                if self.types.peeled(self.func.values[res].ty) != self.info.elem_ty {
                    return false;
                }
                self.has_elem_access = true;
                true
            }
            _ => false,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared projection-path walk for BorrowView on Wrapper, WrapperRef, and tracked Cells"
    )]
    fn step_borrow_from_role(
        &mut self,
        root_v: Option<ValueId>,
        start_ty: TypeId,
        start_role: &LocalReadOnlySliceRole,
        is_ref: bool,
        path: &[Proj],
        mutable: bool,
        uop: &Op,
    ) -> bool {
        let Some(res) = uop.result else {
            return false;
        };
        let res_ty = self.func.values[res].ty;
        let (mut cur_ty, mut rest) = if is_ref {
            let Some((Proj::Deref, tail)) = path.split_first() else {
                return false;
            };
            let Some(pt) = ptr_pointee_peeled(self.types, self.global, start_ty) else {
                return false;
            };
            (pt, tail)
        } else {
            (start_ty, path)
        };
        let mut cur_role = start_role.clone();
        while let Some((step, tail)) = rest.split_first() {
            match &cur_role {
                LocalReadOnlySliceRole::Wrapper(fields) => {
                    let Proj::Field { field, ty } = *step else {
                        return false;
                    };
                    if let Some(next_role) = fields.get(&field) {
                        cur_role = next_role.clone();
                        cur_ty = ty;
                        rest = tail;
                    } else {
                        // Borrowing an untracked sibling field of a multi-field wrapper struct
                        // (e.g. `zip.index`, `zip.len`, or `zip.b`) cannot observe this slice.
                        return !path
                            .iter()
                            .any(|p| matches!(p, Proj::Index(iv) if Some(*iv) == root_v));
                    }
                }
                LocalReadOnlySliceRole::BaseElemPtr | LocalReadOnlySliceRole::OffsetElemPtr => {
                    if let Proj::Field { field, ty } = *step {
                        if is_transparent_field_on_ty(self.types, cur_ty, field) {
                            cur_ty = ty;
                            rest = tail;
                            continue;
                        }
                    }
                    return false;
                }
                LocalReadOnlySliceRole::Slice => {
                    if let Proj::Field { field, ty } = *step {
                        if is_transparent_field_on_ty(self.types, cur_ty, field) {
                            cur_ty = ty;
                            rest = tail;
                            continue;
                        }
                    }
                    return !mutable && self.step_slice_borrow_path(root_v, rest, uop);
                }
                _ => return false,
            }
        }
        match cur_role {
            LocalReadOnlySliceRole::Wrapper(fields) => {
                is_multi_field_wrapper_ty(self.types, self.global, cur_ty)
                    && self.record(res, LocalReadOnlySliceRole::WrapperRef(fields))
            }
            LocalReadOnlySliceRole::BaseElemPtr | LocalReadOnlySliceRole::OffsetElemPtr => {
                is_scalar_slot_field_ref_ty(self.types, self.global, res_ty)
                    && self.record(res, LocalReadOnlySliceRole::ElemPtrFieldRef)
            }
            LocalReadOnlySliceRole::Slice => {
                self.record(res, LocalReadOnlySliceRole::SliceFieldRef)
            }
            _ => false,
        }
    }

    fn step_wrapper_use(
        &mut self,
        v: ValueId,
        fields: &BTreeMap<u32, LocalReadOnlySliceRole>,
        uop: &Op,
    ) -> bool {
        match &uop.kind {
            OpKind::Drop {
                root: Root::Value(r),
                glue: DropGlue::None,
                ..
            } if *r == v => true,
            OpKind::Field {
                base,
                variant: None,
                field,
            } if *base == v => match fields.get(field) {
                Some(f_role) => uop
                    .result
                    .is_some_and(|res| self.record(res, f_role.clone())),
                None => true,
            },
            OpKind::SetField {
                base,
                variant: None,
                field,
                v: rhs,
            } if *base == v && *rhs != v => {
                if fields.contains_key(field) {
                    self.pending_field_writes.push((v, *field, *rhs));
                }
                true
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable,
            } if *r == v => self.step_borrow_from_role(
                Some(v),
                self.func.values[v].ty,
                &LocalReadOnlySliceRole::Wrapper(fields.clone()),
                false,
                path,
                *mutable,
                uop,
            ),
            _ => false,
        }
    }

    fn step_wrapper_ref_use(
        &mut self,
        v: ValueId,
        fields: &BTreeMap<u32, LocalReadOnlySliceRole>,
        uop: &Op,
    ) -> bool {
        match &uop.kind {
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PointerCoercion,
                v: src,
                to,
                ..
            } if *src == v => {
                let Some(res) = uop.result else {
                    return false;
                };
                let Some(from_pt) =
                    ptr_pointee_peeled(self.types, self.global, self.func.values[v].ty)
                else {
                    return false;
                };
                ptr_pointee_peeled(self.types, self.global, *to) == Some(from_pt)
                    && self.record(res, LocalReadOnlySliceRole::WrapperRef(fields.clone()))
            }
            OpKind::Deref(ptr) if *ptr == v => uop.result.is_some_and(|res| {
                self.record(res, LocalReadOnlySliceRole::Wrapper(fields.clone()))
            }),
            OpKind::StoreThrough { ptr, v: rhs } if *ptr == v && *rhs != v => {
                self.pending_store_through_writes.push((v, *rhs));
                true
            }
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                mutable,
            } if *r == v => self.step_borrow_from_role(
                Some(v),
                self.func.values[v].ty,
                &LocalReadOnlySliceRole::Wrapper(fields.clone()),
                true,
                path,
                *mutable,
                uop,
            ),
            _ => false,
        }
    }

    fn step_field_ref_use(&mut self, v: ValueId, is_slice_ref: bool, uop: &Op) -> bool {
        let same_ref_role = if is_slice_ref {
            LocalReadOnlySliceRole::SliceFieldRef
        } else {
            LocalReadOnlySliceRole::ElemPtrFieldRef
        };
        let load_role = if is_slice_ref {
            LocalReadOnlySliceRole::Slice
        } else {
            LocalReadOnlySliceRole::OffsetElemPtr
        };
        match &uop.kind {
            OpKind::BorrowView {
                root: Root::Value(r),
                path,
                ..
            } if *r == v && path.as_slice() == [Proj::Deref] => uop
                .result
                .is_some_and(|res| self.record(res, same_ref_role)),
            OpKind::Cast {
                kind: CastKind::Subtype | CastKind::PointerCoercion,
                v: src,
                to,
                ..
            } if *src == v => {
                let Some(res) = uop.result else {
                    return false;
                };
                let Some(from_pt) =
                    ptr_pointee_peeled(self.types, self.global, self.func.values[v].ty)
                else {
                    return false;
                };
                ptr_pointee_peeled(self.types, self.global, *to) == Some(from_pt)
                    && self.record(res, same_ref_role)
            }
            OpKind::Deref(ptr) if *ptr == v => {
                uop.result.is_some_and(|res| self.record(res, load_role))
            }
            OpKind::Intrinsic { name, args, .. }
                if args.as_slice() == [v] && self.interns.str(*name) == Some("read_via_copy") =>
            {
                uop.result.is_some_and(|res| self.record(res, load_role))
            }
            OpKind::StoreThrough { ptr, v: rhs } if *ptr == v && *rhs != v => {
                self.pending_store_through_writes.push((v, *rhs));
                true
            }
            OpKind::Intrinsic { name, args, .. }
                if args.len() == 2
                    && args[0] == v
                    && args[1] != v
                    && self.interns.str(*name) == Some("write_via_move")
                    && uop
                        .result
                        .is_none_or(|r| self.types.is_zst(self.func.values[r].ty)) =>
            {
                self.pending_store_through_writes.push((v, args[1]));
                true
            }
            _ => false,
        }
    }

    fn step_cell(&mut self, cell: CellId) -> bool {
        let Some(role) = self.cell_roles.get(&cell).cloned() else {
            return false;
        };
        let Some(ops) = self.uses.cell_ops.get(cell.0 as usize) else {
            return false;
        };
        let cell_ty = self.func.cells[cell].ty;
        for &(bi, oi) in ops {
            let Some(uop) = self.func.blocks.get(bi).and_then(|b| b.op(oi)) else {
                return false;
            };
            match &uop.kind {
                OpKind::CellAlloc(c) if *c == cell => {}
                OpKind::Drop {
                    root: Root::Cell(c),
                    glue: DropGlue::None,
                    ..
                } if *c == cell => {}
                OpKind::CellStore { cell: c, v } if *c == cell => {
                    self.pending_cell_stores.push((cell, *v));
                }
                OpKind::CellLoad(c) if *c == cell => {
                    let Some(res) = uop.result else {
                        return false;
                    };
                    if !self.record(res, role.clone()) {
                        return false;
                    }
                }
                OpKind::BorrowView {
                    root: Root::Cell(c),
                    path,
                    mutable,
                } if *c == cell => {
                    if !self.step_borrow_from_role(None, cell_ty, &role, false, path, *mutable, uop)
                    {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }

    fn step_term_uses(&mut self, v: ValueId, role: &LocalReadOnlySliceRole) -> bool {
        if !self
            .uses
            .term_used
            .get(v.0 as usize)
            .copied()
            .unwrap_or(true)
        {
            return true;
        }
        // Slices and slot field refs are never carried across CFG block-arg edges (`physical_slices`
        // / `physical_slots` edge-copy invariant).
        if matches!(
            role,
            LocalReadOnlySliceRole::Slice
                | LocalReadOnlySliceRole::SliceFieldRef
                | LocalReadOnlySliceRole::ElemPtrFieldRef
        ) {
            return false;
        }
        let func = self.func;
        let uses = self.uses;
        let Some(blocks) = uses.term_blocks.get(v.0 as usize) else {
            return false;
        };
        let promoted = role.promote_for_wrapper_or_phi();
        for &bi in blocks {
            let Some(block) = func.blocks.get(bi) else {
                return false;
            };
            let mut check_target = |target: &BlockTarget| -> bool {
                let Some(tblock) = func.blocks.get(target.block) else {
                    return false;
                };
                for (pos, &arg) in target.args.iter().enumerate() {
                    if arg == v {
                        let Some(&param) = tblock.params.get(pos) else {
                            return false;
                        };
                        if !self.record(param, promoted.clone()) {
                            return false;
                        }
                        self.pending_phis.push((target.block, pos, param));
                    }
                }
                true
            };
            match &block.term {
                RTerm::Goto(target) => {
                    if !check_target(target) {
                        return false;
                    }
                }
                RTerm::Switch {
                    scrut,
                    cases,
                    default,
                    ..
                } => {
                    if *scrut == v {
                        return false;
                    }
                    for case in cases {
                        if !check_target(&case.target) {
                            return false;
                        }
                    }
                    if !check_target(default) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }

    fn verify_pending(&self) -> bool {
        for &(a, b) in &self.pending_ptr_diffs {
            let ok = self
                .roles
                .get(&a)
                .is_some_and(LocalReadOnlySliceRole::is_elem_ptr)
                && self
                    .roles
                    .get(&b)
                    .is_some_and(LocalReadOnlySliceRole::is_elem_ptr);
            if !ok {
                return false;
            }
        }
        for &(l, r) in &self.pending_ptr_cmps {
            let ok = self
                .roles
                .get(&l)
                .is_some_and(LocalReadOnlySliceRole::is_elem_ptr)
                && self
                    .roles
                    .get(&r)
                    .is_some_and(LocalReadOnlySliceRole::is_elem_ptr);
            if !ok {
                return false;
            }
        }
        for &(base, field, rhs) in &self.pending_field_writes {
            let Some(LocalReadOnlySliceRole::Wrapper(fields)) = self.roles.get(&base) else {
                return false;
            };
            let Some(expected) = fields.get(&field) else {
                return false;
            };
            let Some(actual) = self.roles.get(&rhs) else {
                return false;
            };
            if !expected.compatible_exact(actual) {
                return false;
            }
        }
        for &(ptr, rhs) in &self.pending_store_through_writes {
            let (Some(ptr_role), Some(rhs_role)) = (self.roles.get(&ptr), self.roles.get(&rhs))
            else {
                return false;
            };
            let ok = match ptr_role {
                LocalReadOnlySliceRole::ElemPtrFieldRef => rhs_role.is_elem_ptr(),
                LocalReadOnlySliceRole::SliceFieldRef => {
                    matches!(rhs_role, LocalReadOnlySliceRole::Slice)
                }
                LocalReadOnlySliceRole::WrapperRef(fields) => {
                    LocalReadOnlySliceRole::Wrapper(fields.clone()).compatible_exact(rhs_role)
                }
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        for &(cell, rhs) in &self.pending_cell_stores {
            let (Some(c_role), Some(rhs_role)) = (self.cell_roles.get(&cell), self.roles.get(&rhs))
            else {
                return false;
            };
            if !c_role.compatible_exact(rhs_role) {
                return false;
            }
        }
        for &(target_block, pos, param) in &self.pending_phis {
            let Some(param_role) = self.roles.get(&param) else {
                return false;
            };
            let Some(preds) = self.uses.incoming_edges.get(target_block.0 as usize) else {
                return false;
            };
            if preds.is_empty() {
                return false;
            }
            for &pred_bi in preds {
                let Some(pred_block) = self.func.blocks.get(pred_bi) else {
                    return false;
                };
                let check_edge = |target: &BlockTarget| -> bool {
                    if target.block != target_block {
                        return true;
                    }
                    target
                        .args
                        .get(pos)
                        .and_then(|arg| self.roles.get(arg))
                        .is_some_and(|arg_role| param_role.compatible_exact(arg_role))
                };
                match &pred_block.term {
                    RTerm::Goto(target) => {
                        if !check_edge(target) {
                            return false;
                        }
                    }
                    RTerm::Switch { cases, default, .. } => {
                        if !cases.iter().all(|c| check_edge(&c.target)) || !check_edge(default) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
        }
        true
    }

    fn run(&mut self, src_arr_ref: ValueId) -> bool {
        while !self.queue.is_empty() || !self.cell_queue.is_empty() {
            while let Some(v) = self.queue.pop() {
                let role = self.roles[&v].clone();
                if !self.step_term_uses(v, &role) {
                    return false;
                }
                let Some(use_list) = self.uses.val_uses.get(v.0 as usize) else {
                    return false;
                };
                for &(bi, oi) in use_list {
                    let Some(uop) = self.func.blocks.get(bi).and_then(|b| b.op(oi)) else {
                        return false;
                    };
                    match self.step_common(v, &role, uop) {
                        SliceStepOutcome::Accepted => continue,
                        SliceStepOutcome::Rejected => return false,
                        SliceStepOutcome::Unhandled => {}
                    }
                    let ok = match &role {
                        LocalReadOnlySliceRole::Slice => self.step_slice_use(v, uop),
                        LocalReadOnlySliceRole::BaseElemPtr
                        | LocalReadOnlySliceRole::OffsetElemPtr => {
                            self.step_elem_use(v, &role, uop)
                        }
                        LocalReadOnlySliceRole::Wrapper(fields) => {
                            self.step_wrapper_use(v, fields, uop)
                        }
                        LocalReadOnlySliceRole::WrapperRef(fields) => {
                            self.step_wrapper_ref_use(v, fields, uop)
                        }
                        LocalReadOnlySliceRole::ElemPtrFieldRef => {
                            self.step_field_ref_use(v, false, uop)
                        }
                        LocalReadOnlySliceRole::SliceFieldRef => {
                            self.step_field_ref_use(v, true, uop)
                        }
                    };
                    if !ok {
                        return false;
                    }
                }
            }
            while let Some(cell) = self.cell_queue.pop() {
                if !self.step_cell(cell) {
                    return false;
                }
            }
        }
        if !self.verify_pending() {
            return false;
        }
        !self.has_elem_access || is_pure_flat_ref_source(self.func, src_arr_ref)
    }
}

/// Fail-closed check matching `i64_pair::arrays::collect_flat_readonly_slice_closure` 1:1:
/// returns `true` iff an immutable `&[u64; N] -> &[u64]` coercion `root` stays strictly within
/// local non-escaping read-only slice/iterator operations that lower directly to `Int32Array(2 * N)`.
#[expect(
    clippy::too_many_arguments,
    reason = "fail-closed local read-only slice audit mirrors i64_pair::arrays lowering requirements"
)]
fn value_used_only_by_local_readonly_slice_ops(
    func: &Func,
    uses: &FuncUseInfo,
    types: &TypeTable,
    interns: &Interns,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    src_arr_ref: ValueId,
    root: ValueId,
    info: FlatI64ArrayInfo,
) -> bool {
    let mut roles = BTreeMap::new();
    roles.insert(root, LocalReadOnlySliceRole::Slice);
    let mut audit = LocalReadOnlySliceAudit {
        func,
        uses,
        types,
        interns,
        global,
        info,
        roles,
        cell_roles: BTreeMap::new(),
        queue: vec![root],
        cell_queue: Vec::new(),
        pending_ptr_diffs: Vec::new(),
        pending_ptr_cmps: Vec::new(),
        pending_field_writes: Vec::new(),
        pending_store_through_writes: Vec::new(),
        pending_cell_stores: Vec::new(),
        pending_phis: Vec::new(),
        has_elem_access: false,
    };
    audit.run(src_arr_ref)
}

#[expect(
    clippy::too_many_arguments,
    reason = "BorrowView audit walks projection path and checks element-pointer non-escape"
)]
fn audit_borrow_view_op(
    func: &Func,
    def_block: RBlockId,
    op: &Op,
    root: Root,
    path: &[Proj],
    uses: &mut Option<FuncUseInfo>,
    interns: &Interns,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let types = &interns.types;
    let Some(mut cur_ty) = func.root_ty(root) else {
        return;
    };
    let mut prefix_has_raw_deref = false;
    let mut prefix_has_subslice = false;
    let mut prefix_has_dyn_index = false;

    for (step_idx, step) in path.iter().enumerate() {
        let peeled = types.peeled(cur_ty);
        match *step {
            Proj::Deref => {
                if let Some(desc) = lookup_desc(peeled, types, global) {
                    match desc.kind {
                        TypeKind::Reference { pointee, .. } => {
                            if desc.js.pointer_form == Some(PointerForm::Slot)
                                && candidates.contains_key(&types.peeled(pointee))
                            {
                                disqualified.insert(types.peeled(pointee));
                            }
                            cur_ty = pointee;
                        }
                        TypeKind::RawPointer { pointee, .. } => {
                            prefix_has_raw_deref = true;
                            if candidates.contains_key(&types.peeled(pointee)) {
                                disqualified.insert(types.peeled(pointee));
                            }
                            cur_ty = pointee;
                        }
                        _ => return,
                    }
                } else {
                    return;
                }
            }
            Proj::Field { ty, .. } => {
                cur_ty = ty;
            }
            Proj::Downcast { .. } => {}
            Proj::Subslice { .. } => {
                if candidates.contains_key(&peeled) {
                    disqualified.insert(peeled);
                }
                prefix_has_subslice = true;
            }
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                if let Some(&info) = candidates.get(&peeled) {
                    let uses_info = uses.get_or_insert_with(|| FuncUseInfo::build(func));
                    let tail_empty = step_idx + 1 == path.len();
                    let prefix_ok = !prefix_has_raw_deref
                        && !prefix_has_subslice
                        && (!prefix_has_dyn_index
                            || op.result.is_some_and(|ep| {
                                elem_ptr_stays_in_block(func, uses_info, ep, def_block)
                            }));
                    let access_count = if tail_empty && prefix_ok {
                        op.result.and_then(|ep| {
                            elem_ptr_is_local_only(
                                func,
                                uses_info,
                                types,
                                interns,
                                global,
                                ep,
                                info.elem_ty,
                            )
                        })
                    } else {
                        None
                    };
                    let elem_ok = access_count.is_some_and(|count| {
                        count <= 1
                            || !matches!(root, Root::Value(rv) if !is_pure_flat_ref_source(func, rv))
                    });
                    if !elem_ok {
                        disqualified.insert(peeled);
                    }
                    return;
                }
                if matches!(*step, Proj::Index(_)) {
                    prefix_has_dyn_index = true;
                }
                let Some(elem) = lookup_desc(peeled, types, global).and_then(|d| match d.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => Some(element),
                    _ => None,
                }) else {
                    return;
                };
                cur_ty = elem;
            }
        }
    }
}

fn elem_ptr_stays_in_block(
    func: &Func,
    uses: &FuncUseInfo,
    ep: ValueId,
    def_block: RBlockId,
) -> bool {
    let mut queue = vec![ep];
    let mut seen = BTreeSet::new();
    seen.insert(ep);
    while let Some(p) = queue.pop() {
        if uses.term_used.get(p.0 as usize).copied().unwrap_or(true) {
            return false;
        }
        let Some(use_list) = uses.val_uses.get(p.0 as usize) else {
            return false;
        };
        for &(bi, oi) in use_list {
            if bi != def_block {
                return false;
            }
            let Some(uop) = func.blocks.get(bi).and_then(|b| b.op(oi)) else {
                return false;
            };
            match &uop.kind {
                OpKind::Copy(s)
                | OpKind::Move(s)
                | OpKind::Cast {
                    kind: CastKind::Subtype | CastKind::PointerCoercion,
                    v: s,
                    ..
                } if *s == p => {
                    if let Some(res) = uop.result {
                        if seen.insert(res) {
                            queue.push(res);
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    ..
                } if *r == p && path.as_slice() == [Proj::Deref] => {
                    if let Some(res) = uop.result {
                        if seen.insert(res) {
                            queue.push(res);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    true
}

/// Returns `Some(access_count)` iff element pointer `ep` (into a `[u64; N]`/`[i64; N]`) only ever
/// feeds local single-element `Deref`, `StoreThrough`, `read_via_copy`, `write_via_move`,
/// `Drop::None`, or safe non-escaping aliases (`Copy`/`Move`/`Cast(Subtype|PointerCoercion)`/
/// reborrow `BorrowView([Deref])`).
fn elem_ptr_is_local_only(
    func: &Func,
    uses: &FuncUseInfo,
    types: &TypeTable,
    interns: &Interns,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    ep: ValueId,
    elem_ty: TypeId,
) -> Option<usize> {
    let peeled_elem = types.peeled(elem_ty);
    let mut queue = vec![ep];
    let mut seen = BTreeSet::new();
    seen.insert(ep);
    let mut access_count = 0usize;
    while let Some(p) = queue.pop() {
        if uses.term_used.get(p.0 as usize).copied().unwrap_or(true) {
            return None;
        }
        let use_list = uses.val_uses.get(p.0 as usize)?;
        for &(bi, oi) in use_list {
            let uop = func.blocks.get(bi).and_then(|b| b.op(oi))?;
            match &uop.kind {
                OpKind::Deref(ptr) if *ptr == p => {
                    let res = uop.result?;
                    if types.peeled(func.values[res].ty) != peeled_elem {
                        return None;
                    }
                    access_count += 1;
                }
                OpKind::Intrinsic { name, args, .. }
                    if args.as_slice() == [p] && interns.str(*name) == Some("read_via_copy") =>
                {
                    let res = uop.result?;
                    if types.peeled(func.values[res].ty) != peeled_elem {
                        return None;
                    }
                    access_count += 1;
                }
                OpKind::StoreThrough { ptr, v } if *ptr == p && *v != p => {
                    if types.peeled(func.values[*v].ty) != peeled_elem {
                        return None;
                    }
                    access_count += 1;
                }
                OpKind::Intrinsic { name, args, .. }
                    if args.len() == 2
                        && args[0] == p
                        && args[1] != p
                        && interns.str(*name) == Some("write_via_move") =>
                {
                    if types.peeled(func.values[args[1]].ty) != peeled_elem
                        || uop.result.is_some_and(|r| !types.is_zst(func.values[r].ty))
                    {
                        return None;
                    }
                    access_count += 1;
                }
                OpKind::Drop {
                    root: Root::Value(r),
                    path,
                    glue: DropGlue::None,
                } if *r == p && path.is_empty() => {}
                OpKind::Copy(src)
                | OpKind::Move(src)
                | OpKind::Cast {
                    kind: CastKind::Subtype,
                    v: src,
                    ..
                } if *src == p => {
                    let res = uop.result?;
                    if seen.insert(res) {
                        queue.push(res);
                    }
                }
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: src,
                    to,
                    ..
                } if *src == p => {
                    if ptr_pointee_peeled(types, global, *to) != Some(peeled_elem) {
                        return None;
                    }
                    let res = uop.result?;
                    if seen.insert(res) {
                        queue.push(res);
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(r),
                    path,
                    ..
                } if *r == p && path.as_slice() == [Proj::Deref] => {
                    let res = uop.result?;
                    if seen.insert(res) {
                        queue.push(res);
                    }
                }
                _ => return None,
            }
        }
    }
    Some(access_count)
}

#[expect(
    clippy::too_many_arguments,
    reason = "RawView audit walks path and disqualifies any touched candidate array"
)]
fn audit_raw_view_op(
    func: &Func,
    op: &Op,
    root: Root,
    path: &[Proj],
    types: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    if let Some(res_ty) = op.result.and_then(|r| func.ty(r)) {
        if let Some(pt) = value::pointee_of(types, res_ty) {
            disqualify_direct_or_array_elem(
                pt,
                Some(types),
                global,
                candidates,
                candidate_bearing,
                disqualified,
            );
        }
    }
    let Some(mut cur_ty) = func.root_ty(root) else {
        return;
    };
    for step in path {
        let peeled = types.peeled(cur_ty);
        if candidates.contains_key(&peeled) {
            disqualified.insert(peeled);
        }
        match *step {
            Proj::Deref => {
                let Some(pt) = value::pointee_of(types, cur_ty) else {
                    return;
                };
                cur_ty = pt;
            }
            Proj::Field { ty, .. } => {
                cur_ty = ty;
            }
            Proj::Downcast { .. } | Proj::Subslice { .. } => {}
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(elem) = lookup_desc(peeled, types, global).and_then(|d| match d.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => Some(element),
                    _ => None,
                }) else {
                    return;
                };
                cur_ty = elem;
            }
        }
    }
    let final_peeled = types.peeled(cur_ty);
    if candidates.contains_key(&final_peeled) {
        disqualified.insert(final_peeled);
    }
}

fn audit_drop_op(
    func: &Func,
    root: Root,
    path: &[Proj],
    types: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let Some(mut cur_ty) = func.root_ty(root) else {
        return;
    };
    for step in path {
        let peeled = types.peeled(cur_ty);
        if candidates.contains_key(&peeled) {
            disqualified.insert(peeled);
        }
        match *step {
            Proj::Deref => {
                let Some(pt) = value::pointee_of(types, cur_ty) else {
                    return;
                };
                cur_ty = pt;
            }
            Proj::Field { ty, .. } => cur_ty = ty,
            Proj::Downcast { .. } | Proj::Subslice { .. } => {}
            Proj::Index(_) | Proj::ConstantIndex { .. } => {
                let Some(elem) = lookup_desc(peeled, types, global).and_then(|d| match d.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => Some(element),
                    _ => None,
                }) else {
                    return;
                };
                cur_ty = elem;
            }
        }
    }
    let final_peeled = types.peeled(cur_ty);
    if candidates.contains_key(&final_peeled) {
        disqualified.insert(final_peeled);
    }
}

fn is_safe_non_memory_intrinsic(name: &str) -> bool {
    matches!(
        name,
        "ptr_metadata"
            | "black_box"
            | "likely"
            | "unlikely"
            | "rustc_peek"
            | "assume"
            | "cold_path"
            | "abort"
            | "abort_immediate"
            | "unreachable"
            | "caller_location"
            | "type_id"
            | "type_name"
            | "size_of"
            | "min_align_of"
            | "align_of"
            | "needs_drop"
            | "discriminant_value"
            | "forget"
            | "const_eval_select"
            | "ub_checks"
            | "contract_checks"
            | "assert_inhabited"
            | "assert_zero_valid"
            | "assert_mem_uninitialized_valid"
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "intrinsic audit checks memory/volatile/atomic/transmute/raw-eq intrinsics fail-closed"
)]
fn audit_intrinsic_op(
    func: &Func,
    op: &Op,
    name: Option<&str>,
    itypes: &[TypeId],
    args: &[ValueId],
    types: &TypeTable,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    if name.is_some_and(is_safe_non_memory_intrinsic) {
        return;
    }
    if matches!(name, Some("transmute" | "transmute_unchecked")) && args.len() == 1 {
        if let (Some(from_ty), Some(to_ty)) = (func.ty(args[0]), op.result.and_then(|r| func.ty(r)))
        {
            let to_peeled = types.peeled(to_ty);
            if !types.crosses_transparent_union(to_ty) {
                if let Some(&info) = candidates.get(&to_peeled) {
                    if is_maybe_uninit_array_of_global(types, global, from_ty, info)
                        && itypes.iter().all(|&it| {
                            !candidate_bearing.contains(&it)
                                || types.peeled(it) == to_peeled
                                || is_maybe_uninit_array_of_global(types, global, it, info)
                        })
                    {
                        return;
                    }
                }
            }
        }
    }
    // Fail-closed: any raw-memory, volatile, atomic, transmute, copy, swap, comparison, offset,
    // or unknown intrinsic disqualifies all candidates structurally reachable from its type
    // arguments, operand types, pointee types, and result type.
    let all_tys = itypes
        .iter()
        .copied()
        .chain(args.iter().filter_map(|&a| func.ty(a)))
        .chain(op.result.and_then(|r| func.ty(r)));
    for ty in all_tys {
        if !candidate_bearing.contains(&ty) {
            continue;
        }
        disqualify_inline_contained(
            ty,
            Some(types),
            global,
            candidates,
            candidate_bearing,
            disqualified,
        );
        if let Some(pt) = value::pointee_of(types, ty).or_else(|| peel_ptr_pointee(types, ty)) {
            disqualify_inline_contained(
                pt,
                Some(types),
                global,
                candidates,
                candidate_bearing,
                disqualified,
            );
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "ConstTree audit verifies static paths, Dyn vtables, and scalar constant representability"
)]
fn audit_const_tree(
    root: &ConstTree,
    root_ty: TypeId,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    candidate_bearing: &BTreeSet<TypeId>,
    escape_roots: &mut Vec<(TypeId, TypeEscapeFlags)>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let types = &interns.types;
    let mut stack: Vec<(&ConstTree, Option<TypeId>)> = vec![(root, Some(root_ty))];
    while let Some((tree, ty_opt)) = stack.pop() {
        if let Some(ty) = ty_opt {
            let peeled = types.peeled(ty);
            if let Some(&info) = candidates.get(&peeled) {
                if extract_const_i64_array_bits(info, tree, types).is_none() {
                    disqualified.insert(peeled);
                }
            }
        }
        match tree {
            ConstTree::StaticField { target, path } => {
                audit_static_path(
                    target,
                    path.iter(),
                    false,
                    interns,
                    table,
                    global,
                    candidates,
                    disqualified,
                );
            }
            ConstTree::StaticSlice { target, path, .. } => {
                audit_static_path(
                    target,
                    path.iter(),
                    true,
                    interns,
                    table,
                    global,
                    candidates,
                    disqualified,
                );
            }
            ConstTree::Global { target, offset } => {
                if *offset != 0 {
                    if let mires_object::jir::semantic::GlobalReference::Static(stat) = target {
                        if let Some(s_item) = interns.str(stat.link_name).and_then(|n| table.get(n))
                        {
                            if let (Some(s_body), Some(s_interns)) = (
                                s_item.jir.body().and_then(Body::as_static),
                                s_item.jir.interns(),
                            ) {
                                disqualify_type_closure(s_body.ty, s_interns, global, disqualified);
                            }
                        }
                    }
                }
            }
            ConstTree::Dyn { data, concrete, .. } => {
                if candidate_bearing.contains(concrete) {
                    escape_roots.push((*concrete, TypeEscapeFlags::VTABLE_CONCRETE));
                }
                stack.push((data, Some(*concrete)));
            }
            ConstTree::Reference(inner) => {
                let inner_ty = ty_opt.and_then(|t| value::pointee_of(types, t));
                stack.push((inner, inner_ty));
            }
            ConstTree::Aggregate(subs) => {
                let sub_tys = ty_opt.and_then(|t| {
                    let desc = lookup_desc(types.peeled(t), types, global)?;
                    match &desc.kind {
                        TypeKind::Adt {
                            kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
                            ..
                        } => Some(fields.iter().map(|f| f.ty).collect::<Vec<_>>()),
                        TypeKind::Tuple(elems)
                        | TypeKind::Closure { upvars: elems, .. }
                        | TypeKind::CoroutineClosure { upvars: elems, .. } => Some(elems.clone()),
                        TypeKind::Array { element, .. } => Some(vec![*element; subs.len()]),
                        _ => None,
                    }
                });
                match sub_tys {
                    Some(ts) if ts.len() == subs.len() => {
                        for (sub, st) in subs.iter().zip(ts) {
                            stack.push((sub, Some(st)));
                        }
                    }
                    _ => {
                        for sub in subs {
                            stack.push((sub, None));
                        }
                    }
                }
            }
            ConstTree::Variant { variant, fields } => {
                let field_tys = ty_opt.and_then(|t| {
                    let desc = lookup_desc(types.peeled(t), types, global)?;
                    if let TypeKind::Adt {
                        kind: AdtKind::Enum { variants, .. },
                        ..
                    } = &desc.kind
                    {
                        variants
                            .get(*variant as usize)
                            .map(|v| v.fields.iter().map(|f| f.ty).collect::<Vec<_>>())
                    } else {
                        None
                    }
                });
                match field_tys {
                    Some(ts) if ts.len() == fields.len() => {
                        for (sub, st) in fields.iter().zip(ts) {
                            stack.push((sub, Some(st)));
                        }
                    }
                    _ => {
                        for sub in fields {
                            stack.push((sub, None));
                        }
                    }
                }
            }
            ConstTree::Slice(subs) | ConstTree::ConstSlot { elements: subs, .. } => {
                let elem_ty = ty_opt.map(|t| {
                    let pt = value::pointee_of(types, t).unwrap_or(t);
                    match lookup_desc(types.peeled(pt), types, global).map(|d| &d.kind) {
                        Some(TypeKind::Slice(el) | TypeKind::Array { element: el, .. }) => *el,
                        _ => pt,
                    }
                });
                for sub in subs {
                    stack.push((sub, elem_ty));
                }
            }
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. } => {}
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "static path audit checks StaticField/StaticSlice traversals through candidate arrays"
)]
fn audit_static_path<'p>(
    target: &StaticRef,
    path: impl IntoIterator<Item = &'p StaticStep>,
    is_slice: bool,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    candidates: &BTreeMap<TypeId, FlatI64ArrayInfo>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let Some(static_name) = interns.str(target.link_name) else {
        return;
    };
    let Some(static_item) = table.get(static_name) else {
        return;
    };
    let (Some(s_body), Some(s_interns)) = (
        static_item.jir.body().and_then(Body::as_static),
        static_item.jir.interns(),
    ) else {
        return;
    };
    let mut cur = s_body.ty;
    for step in path {
        let peeled = peel_global(cur, global);
        match step {
            StaticStep::Field(field_name) => {
                let wanted = interns.str(*field_name);
                let next = lookup_desc(peeled, &s_interns.types, global).and_then(|desc| {
                    let fields = match &desc.kind {
                        TypeKind::Adt {
                            kind: AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. },
                            ..
                        } => fields.as_slice(),
                        TypeKind::Adt {
                            kind: AdtKind::Enum { variants, .. },
                            ..
                        } => variants.first()?.fields.as_slice(),
                        _ => return None,
                    };
                    fields.iter().find_map(|f| {
                        let fname = match f.key {
                            FieldKey::Name(id) => s_interns.str(id).map(str::to_owned),
                            FieldKey::Index(i) => Some(format!("_{i}")),
                            FieldKey::Transparent => None,
                        };
                        (fname.as_deref() == wanted).then_some(f.ty)
                    })
                });
                let Some(next_ty) = next else {
                    disqualify_type_closure(s_body.ty, s_interns, global, disqualified);
                    return;
                };
                cur = next_ty;
            }
            StaticStep::Index(idx) => {
                // Indexing into a candidate `[u64; N]` via a `ConstTree::StaticField`/`StaticSlice`
                // emits direct `STATIC[idx]` expecting `BigInt[]`; disqualify the array.
                if candidates.contains_key(&peeled) {
                    disqualified.insert(peeled);
                }
                let Some(desc) = lookup_desc(peeled, &s_interns.types, global) else {
                    disqualify_type_closure(s_body.ty, s_interns, global, disqualified);
                    return;
                };
                match &desc.kind {
                    TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                        cur = *element;
                    }
                    TypeKind::Tuple(elems) => {
                        let Some(&next_ty) = elems.get(*idx as usize) else {
                            disqualify_type_closure(s_body.ty, s_interns, global, disqualified);
                            return;
                        };
                        cur = next_ty;
                    }
                    _ => {
                        disqualify_type_closure(s_body.ty, s_interns, global, disqualified);
                        return;
                    }
                }
            }
        }
    }
    if is_slice {
        let final_peeled = peel_global(cur, global);
        if candidates.contains_key(&final_peeled) {
            disqualified.insert(final_peeled);
        }
    }
}

fn disqualify_type_closure(
    root: TypeId,
    interns: &Interns,
    global: &BTreeMap<TypeId, TypeDescriptor>,
    disqualified: &mut BTreeSet<TypeId>,
) {
    let mut visited = BTreeSet::new();
    visit_reachable_types(
        [root],
        |ty| lookup_desc(ty, &interns.types, global),
        Some(interns),
        ChildTypeMode::Full,
        &mut visited,
        |ty, _| {
            disqualified.insert(ty);
            true
        },
    );
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mires_jir_ssa::repr::{Carrier, CellDef, CellId, Op, RBlock, RTerm, ValueDef, ValueId};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
    use mires_object::jir::semantic::{
        AbiSignature, BodySemantic, CallSemantic, DefinitionId, FnBody, ItemId, Signature,
        VtableBody,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{AdtMeta, IntFacts, JsFacts, LayoutFacts};

    use super::*;
    use crate::item::{ItemMap, LinkJir, Linkage};

    const UNIT: TypeId = TypeId(1);
    const USIZE: TypeId = TypeId(2);
    const U64: TypeId = TypeId(3);
    const I64: TypeId = TypeId(4);
    const U8: TypeId = TypeId(5);
    const ARR_U64_8: TypeId = TypeId(10);
    const ARR_I64_4: TypeId = TypeId(11);
    const ARR_U64_80: TypeId = TypeId(12);
    const REF_ARR8: TypeId = TypeId(20);
    const MUT_ARR8: TypeId = TypeId(21);
    const REF_ARR4: TypeId = TypeId(22);
    const MUT_ARR4: TypeId = TypeId(23);
    const REF_ARR80: TypeId = TypeId(24);
    const RAW_ARR80: TypeId = TypeId(25);
    const REF_U64: TypeId = TypeId(30);
    const MUT_U64: TypeId = TypeId(31);
    const REF_I64: TypeId = TypeId(32);
    const MUT_I64: TypeId = TypeId(33);
    const SLICE_U64: TypeId = TypeId(40);
    const REF_SLICE_U64: TypeId = TypeId(41);
    const RAW_U8: TypeId = TypeId(42);
    const STATE_STRUCT: TypeId = TypeId(50);
    const MUT_STATE_STRUCT: TypeId = TypeId(51);
    const UNION_WITH_ARR8: TypeId = TypeId(60);

    fn base_js(id: TypeId, is_indirect: bool) -> JsFacts {
        JsFacts {
            int: None,
            is_indirect,
            needs_clone: is_indirect,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
    }

    fn mk_int(id: TypeId, width: IntWidth, signed: bool) -> TypeDescriptor {
        let mut js = base_js(id, false);
        js.int = Some(IntFacts { width, signed });
        let sz = u64::from(width.bytes());
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: LayoutFacts::sized(sz, NonZeroU64::new(sz).unwrap()),
            js,
        }
    }

    fn mk_arr(id: TypeId, element: TypeId, length: u64) -> TypeDescriptor {
        let mut js = base_js(id, true);
        js.fields = vec![FieldDescriptor {
            key: FieldKey::Index(0),
            ty: element,
            offset: 0,
        }];
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Array { element, length },
            layout: LayoutFacts::sized(length * 8, NonZeroU64::new(8).unwrap()),
            js,
        }
    }

    fn mk_ref(id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm) -> TypeDescriptor {
        let mut js = base_js(id, false);
        js.pointer_form = Some(form);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js,
        }
    }

    fn mk_raw(id: TypeId, pointee: TypeId, mutable: bool) -> TypeDescriptor {
        let mut js = base_js(id, false);
        js.pointer_form = Some(PointerForm::Thin);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer { pointee, mutable },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
            js,
        }
    }

    fn base_interns() -> Interns {
        let mut interns = Interns::new();
        let f_state = interns.intern_str("state");
        let s_name = interns.intern_str("StateBox");
        interns.intern_type(TypeDescriptor {
            id: UNIT,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_js(UNIT, false),
        });
        interns.intern_type(mk_int(USIZE, IntWidth::W32, false));
        interns.intern_type(mk_int(U64, IntWidth::W64, false));
        interns.intern_type(mk_int(I64, IntWidth::W64, true));
        interns.intern_type(mk_int(U8, IntWidth::W8, false));
        interns.intern_type(mk_arr(ARR_U64_8, U64, 8));
        interns.intern_type(mk_arr(ARR_I64_4, I64, 4));
        interns.intern_type(mk_arr(ARR_U64_80, U64, 80));
        interns.intern_type(mk_ref(REF_ARR8, ARR_U64_8, false, PointerForm::Thin));
        interns.intern_type(mk_ref(MUT_ARR8, ARR_U64_8, true, PointerForm::Thin));
        interns.intern_type(mk_ref(REF_ARR4, ARR_I64_4, false, PointerForm::Thin));
        interns.intern_type(mk_ref(MUT_ARR4, ARR_I64_4, true, PointerForm::Thin));
        interns.intern_type(mk_ref(REF_ARR80, ARR_U64_80, false, PointerForm::Thin));
        interns.intern_type(mk_raw(RAW_ARR80, ARR_U64_80, false));
        interns.intern_type(mk_ref(REF_U64, U64, false, PointerForm::Slot));
        interns.intern_type(mk_ref(MUT_U64, U64, true, PointerForm::Slot));
        interns.intern_type(mk_ref(REF_I64, I64, false, PointerForm::Slot));
        interns.intern_type(mk_ref(MUT_I64, I64, true, PointerForm::Slot));
        interns.intern_type(TypeDescriptor {
            id: SLICE_U64,
            name: None,
            kind: TypeKind::Slice(U64),
            layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(8).unwrap()),
            js: base_js(SLICE_U64, true),
        });
        interns.intern_type(mk_ref(
            REF_SLICE_U64,
            SLICE_U64,
            false,
            PointerForm::FatSlice,
        ));
        interns.intern_type(mk_raw(RAW_U8, U8, false));
        let fields = vec![FieldDescriptor {
            key: FieldKey::Name(f_state),
            ty: ARR_U64_8,
            offset: 0,
        }];
        let mut st_js = base_js(STATE_STRUCT, true);
        st_js.fields = fields.clone();
        interns.intern_type(TypeDescriptor {
            id: STATE_STRUCT,
            name: Some(s_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 100,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: s_name,
                    fields,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(64, NonZeroU64::new(8).unwrap()),
            js: st_js,
        });
        interns.intern_type(mk_ref(
            MUT_STATE_STRUCT,
            STATE_STRUCT,
            true,
            PointerForm::Thin,
        ));
        interns
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "unit-test LinkItem/Func fixture builder"
    )]
    fn mk_fn_item(
        name: &str,
        item_hash: u64,
        interns: Arc<Interns>,
        args: Vec<TypeId>,
        result: TypeId,
        exported: bool,
        ops: Vec<Op>,
        values: Vec<TypeId>,
        cells: Vec<TypeId>,
    ) -> (JsName, LinkItem, Func) {
        let js_name = JsName::new(name.to_owned());
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: item_hash,
            },
            instantiation: 0,
        };
        let sig = Signature {
            arguments: args.clone(),
            result,
            abi: AbiSignature::default(),
        };
        let body = Body::Function(FnBody {
            item: item_id,
            signature: sig.clone(),
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let mut func_values = IndexVec::new();
        for ty in values {
            func_values.push(ValueDef {
                ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            });
        }
        let mut func_cells = IndexVec::new();
        for ty in cells {
            func_cells.push(CellDef {
                ty,
                boxed: false,
                origin: OriginId(0),
            });
        }
        let params: Vec<ValueId> = (0..args.len() as u32).map(ValueId).collect();
        let mut blocks = IndexVec::new();
        blocks.push(RBlock {
            params,
            plain_ops: ops,
            term: RTerm::Return(None),
        });
        let func = Func {
            item: item_id,
            sig,
            values: func_values,
            cells: func_cells,
            blocks,
        };
        let linkage = if exported {
            Linkage::exported(js_name.clone())
        } else {
            Linkage::internal()
        };
        let summary = ItemSummary::synthetic_available(js_name.clone(), Some(item_id))
            .with_kind(ItemKind::Fn)
            .with_linkage(linkage.clone());
        let jir = LinkJir::from_decoded(
            summary,
            body,
            OriginTable::empty(mires_object::jir::StrId(0)),
            interns,
        );
        let item = LinkItem {
            name: js_name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage,
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir,
        };
        (js_name, item, func)
    }

    fn run_plan(items: Vec<(JsName, LinkItem, Option<Func>)>) -> FlatI64ArrayPlan {
        let mut table = BTreeMap::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut live = BTreeSet::new();
        for (name, item, func) in items {
            live.insert(name.clone());
            table.insert(name.clone(), item);
            if let Some(f) = func {
                funcs.insert(name, Ok(f));
            }
        }
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
        FlatI64ArrayPlan::analyze(&table, &funcs, &repr_bodies, &live, &Opts::default())
    }

    #[test]
    fn commits_internal_u64_and_i64_arrays_with_struct_field_copy_and_const_dyn_indexing() {
        let interns = Arc::new(base_interns());
        // Internal function working on `&mut StateBox`, `&mut [u64; 8]`, `&mut [i64; 4]`:
        // copies `*state` into local cell, reads/writes const & dynamic indices, and checks
        // `PtrMetadata` on a coerced `&[u64]` slice (allowed!).
        let ops = vec![
            // v3 = BorrowView(v0, [Deref, Field(0)]) -> &mut [u64; 8]
            Op {
                result: Some(ValueId(3)),
                kind: OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: ARR_U64_8,
                        },
                    ],
                    mutable: true,
                },
                origin: OriginId(0),
            },
            // v4 = Deref(v3) -> [u64; 8]
            Op {
                result: Some(ValueId(4)),
                kind: OpKind::Deref(ValueId(3)),
                origin: OriginId(0),
            },
            // CellAlloc(0); CellStore(0, v4)
            Op {
                result: None,
                kind: OpKind::CellAlloc(CellId(0)),
                origin: OriginId(0),
            },
            Op {
                result: None,
                kind: OpKind::CellStore {
                    cell: CellId(0),
                    v: ValueId(4),
                },
                origin: OriginId(0),
            },
            // v5 = BorrowView(v3, [Deref, Index(v2)]) -> &mut u64 (dynamic index)
            Op {
                result: Some(ValueId(5)),
                kind: OpKind::BorrowView {
                    root: Root::Value(ValueId(3)),
                    path: vec![Proj::Deref, Proj::Index(ValueId(2))],
                    mutable: true,
                },
                origin: OriginId(0),
            },
            // v6 = Deref(v5) -> u64
            Op {
                result: Some(ValueId(6)),
                kind: OpKind::Deref(ValueId(5)),
                origin: OriginId(0),
            },
            // StoreThrough(v5, v6)
            Op {
                result: None,
                kind: OpKind::StoreThrough {
                    ptr: ValueId(5),
                    v: ValueId(6),
                },
                origin: OriginId(0),
            },
            // v7 = Cast(PointerCoercion, v3 -> &[u64]) consumed ONLY by PtrMetadata!
            Op {
                result: Some(ValueId(7)),
                kind: OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: ValueId(3),
                    from: MUT_ARR8,
                    to: REF_SLICE_U64,
                },
                origin: OriginId(0),
            },
            // v8 = Unary(PtrMetadata, v7) -> usize
            Op {
                result: Some(ValueId(8)),
                kind: OpKind::Unary {
                    op: UnaryOp::PtrMetadata,
                    v: ValueId(7),
                    ty: REF_SLICE_U64,
                },
                origin: OriginId(0),
            },
            // v9 = BorrowView(v1, [Deref, ConstantIndex(2)]) -> &mut i64
            Op {
                result: Some(ValueId(9)),
                kind: OpKind::BorrowView {
                    root: Root::Value(ValueId(1)),
                    path: vec![
                        Proj::Deref,
                        Proj::ConstantIndex {
                            offset: 2,
                            min_length: 4,
                            from_end: false,
                        },
                    ],
                    mutable: true,
                },
                origin: OriginId(0),
            },
            // v10 = Deref(v9) -> i64
            Op {
                result: Some(ValueId(10)),
                kind: OpKind::Deref(ValueId(9)),
                origin: OriginId(0),
            },
            // StoreThrough(v9, v10)
            Op {
                result: None,
                kind: OpKind::StoreThrough {
                    ptr: ValueId(9),
                    v: ValueId(10),
                },
                origin: OriginId(0),
            },
        ];
        let values = vec![
            MUT_STATE_STRUCT, // 0
            MUT_ARR4,         // 1
            USIZE,            // 2
            MUT_ARR8,         // 3
            ARR_U64_8,        // 4
            MUT_U64,          // 5
            U64,              // 6
            REF_SLICE_U64,    // 7
            USIZE,            // 8
            MUT_I64,          // 9
            I64,              // 10
        ];
        let (n, item, func) = mk_fn_item(
            "compress",
            1,
            interns.clone(),
            vec![MUT_STATE_STRUCT, MUT_ARR4, USIZE],
            UNIT,
            false,
            ops,
            values,
            vec![ARR_U64_8],
        );
        let plan = run_plan(vec![(n, item, Some(func))]);
        assert_eq!(
            plan.info(&interns.types, ARR_U64_8),
            Some(FlatI64ArrayInfo {
                len: 8,
                signed: false,
                elem_ty: U64,
            })
        );
        assert_eq!(
            plan.info(&interns.types, ARR_I64_4),
            Some(FlatI64ArrayInfo {
                len: 4,
                signed: true,
                elem_ty: I64,
            })
        );
        // `RAW_ARR80` exists in the interns table so ARR_U64_80 is cleanly disqualified without
        // affecting distinct ARR_U64_8 or ARR_I64_4!
        const { assert!(FLAT_I64_ARRAY_LOWERING_READY) };
        assert!(!plan.contains(&interns.types, ARR_U64_80));
        assert_eq!(plan.types().collect::<Vec<_>>(), vec![ARR_U64_8, ARR_I64_4]);
        assert_eq!(plan.committed_types().len(), 2);
    }

    #[test]
    fn declines_on_export_escaping_slice_and_escaping_elem_ref() {
        // 1. Exported function taking `&[u64; 8]` disqualifies ARR_U64_8 (but keeps ARR_I64_4).
        {
            let interns = Arc::new(base_interns());
            let (n, item, func) = mk_fn_item(
                "exported_api",
                10,
                interns.clone(),
                vec![REF_ARR8],
                UNIT,
                true,
                Vec::new(),
                vec![REF_ARR8],
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(!plan.contains(&interns.types, ARR_U64_8));
            assert!(plan.contains(&interns.types, ARR_I64_4));
        }

        // 2. PointerCoercion `&[u64; 8] -> &[u64]` passed to a call (not PtrMetadata-only) declines.
        {
            let mut interns_raw = base_interns();
            let sink_sym = interns_raw.intern_str("consume_slice");
            let interns = Arc::new(interns_raw);
            let ops = vec![
                Op {
                    result: Some(ValueId(1)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: REF_ARR8,
                        to: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 7,
                                    local_hash: 99,
                                },
                                instantiation: 0,
                            },
                            link_name: sink_sym,
                        },
                        args: vec![ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    origin: OriginId(0),
                },
            ];
            let (n, item, func) = mk_fn_item(
                "coerce_escape",
                11,
                interns.clone(),
                vec![REF_ARR8],
                UNIT,
                false,
                ops,
                vec![REF_ARR8, REF_SLICE_U64],
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(!plan.contains(&interns.types, ARR_U64_8));
            assert!(plan.contains(&interns.types, ARR_I64_4));
        }

        // 3. Escaping `&mut u64` element ref passed to a call declines ARR_U64_8.
        {
            let mut interns_raw = base_interns();
            let mutate_sym = interns_raw.intern_str("mutate_elem");
            let interns = Arc::new(interns_raw);
            let ops = vec![
                Op {
                    result: Some(ValueId(1)),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::ConstantIndex {
                                offset: 1,
                                min_length: 8,
                                from_end: false,
                            },
                        ],
                        mutable: true,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 7,
                                    local_hash: 98,
                                },
                                instantiation: 0,
                            },
                            link_name: mutate_sym,
                        },
                        args: vec![ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    origin: OriginId(0),
                },
            ];
            let (n, item, func) = mk_fn_item(
                "elem_escape",
                12,
                interns.clone(),
                vec![MUT_ARR8],
                UNIT,
                false,
                ops,
                vec![MUT_ARR8, MUT_U64],
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(!plan.contains(&interns.types, ARR_U64_8));
            assert!(plan.contains(&interns.types, ARR_I64_4));
        }
    }

    #[test]
    fn declines_on_intrinsics_raw_cast_union_and_vtable() {
        // 4. `volatile_load` / `copy_nonoverlapping` / raw `*const u8` PtrToPtr declines ARR_U64_8.
        for intrinsic_name in ["volatile_load", "copy_nonoverlapping"] {
            let mut interns_raw = base_interns();
            let iname = interns_raw.intern_str(intrinsic_name);
            let interns = Arc::new(interns_raw);
            let ops = vec![Op {
                result: Some(ValueId(1)),
                kind: OpKind::Intrinsic {
                    name: iname,
                    types: vec![ARR_U64_8],
                    fallback: None,
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                },
                origin: OriginId(0),
            }];
            let (n, item, func) = mk_fn_item(
                "intrinsic_touch",
                13,
                interns.clone(),
                vec![REF_ARR8],
                UNIT,
                false,
                ops,
                vec![REF_ARR8, ARR_U64_8],
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                !plan.contains(&interns.types, ARR_U64_8),
                "{intrinsic_name} must disqualify ARR_U64_8"
            );
            assert!(plan.contains(&interns.types, ARR_I64_4));
        }

        // 5. Raw `*const u8` cast on enclosing struct `&mut StateBox` declines ARR_U64_8.
        {
            let interns = Arc::new(base_interns());
            let ops = vec![Op {
                result: Some(ValueId(1)),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: MUT_STATE_STRUCT,
                    to: RAW_U8,
                },
                origin: OriginId(0),
            }];
            let (n, item, func) = mk_fn_item(
                "struct_raw_cast",
                14,
                interns.clone(),
                vec![MUT_STATE_STRUCT],
                UNIT,
                false,
                ops,
                vec![MUT_STATE_STRUCT, RAW_U8],
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(!plan.contains(&interns.types, ARR_U64_8));
            assert!(plan.contains(&interns.types, ARR_I64_4));
        }

        // 6. `AdtKind::Union` containing ARR_U64_8 declines ARR_U64_8.
        {
            let mut interns_raw = base_interns();
            let u_name = interns_raw.intern_str("UnionArr");
            let f_a = interns_raw.intern_str("a");
            let u_fields = vec![FieldDescriptor {
                key: FieldKey::Name(f_a),
                ty: ARR_U64_8,
                offset: 0,
            }];
            let mut u_js = base_js(UNION_WITH_ARR8, true);
            u_js.fields = u_fields.clone();
            interns_raw.intern_type(TypeDescriptor {
                id: UNION_WITH_ARR8,
                name: Some(u_name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 200,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Union {
                        name: u_name,
                        fields: u_fields,
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(64, NonZeroU64::new(8).unwrap()),
                js: u_js,
            });
            let interns = Arc::new(interns_raw);
            let (n, item, func) = mk_fn_item(
                "uses_union",
                15,
                interns.clone(),
                vec![],
                UNIT,
                false,
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(!plan.contains(&interns.types, ARR_U64_8));
            assert!(plan.contains(&interns.types, ARR_I64_4));
        }

        // 7. `Vtable` referencing `StateBox` (which contains ARR_U64_8) declines ARR_U64_8.
        {
            let interns = Arc::new(base_interns());
            let (fn_name, fn_item, fn_func) = mk_fn_item(
                "internal_fn",
                16,
                interns.clone(),
                vec![],
                UNIT,
                false,
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
            let vt_name = JsName::new("vtable_state".to_owned());
            let vt_body = Body::Vtable(VtableBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 7,
                        local_hash: 900,
                    },
                    instantiation: 0,
                },
                concrete: STATE_STRUCT,
                trait_ref: None,
                size: 64,
                align: NonZeroU64::new(8).unwrap(),
                drop_in_place: None,
                methods: Vec::new(),
            });
            let vt_summary =
                ItemSummary::synthetic_available(vt_name.clone(), None).with_kind(ItemKind::Vtable);
            let vt_item = LinkItem {
                name: vt_name.clone(),
                kind: ItemKind::Vtable,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "vtable_state".to_owned(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: LinkJir::from_decoded(
                    vt_summary,
                    vt_body,
                    OriginTable::empty(mires_object::jir::StrId(0)),
                    interns.clone(),
                ),
            };
            let plan = run_plan(vec![
                (fn_name, fn_item, Some(fn_func)),
                (vt_name, vt_item, None),
            ]);
            assert!(!plan.contains(&interns.types, ARR_U64_8));
            assert!(plan.contains(&interns.types, ARR_I64_4));
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "multi-case test fixture verifying accepted and rejected coercion shapes"
    )]
    fn flat_i64_array_accepts_local_readonly_slice_iter_coercion_and_rejects_mut_or_escaping() {
        const RAW_SLICE_U64: TypeId = TypeId(70);
        const RAW_U64: TypeId = TypeId(71);
        const MUT_RAW_U64: TypeId = TypeId(72);
        const NONNULL_U64: TypeId = TypeId(73);
        const MUT_SLICE_U64: TypeId = TypeId(74);

        let mk_iter_interns = || {
            let mut interns = base_interns();
            let nn_name = interns.intern_str("NonNull");
            let ptr_field = interns.intern_str("pointer");
            interns.intern_type(mk_raw(RAW_SLICE_U64, SLICE_U64, false));
            interns.intern_type(mk_raw(RAW_U64, U64, false));
            interns.intern_type(mk_raw(MUT_RAW_U64, U64, true));
            interns.intern_type(mk_ref(
                MUT_SLICE_U64,
                SLICE_U64,
                true,
                PointerForm::FatSlice,
            ));
            let nn_fields = vec![FieldDescriptor {
                key: FieldKey::Name(ptr_field),
                ty: RAW_U64,
                offset: 0,
            }];
            let mut nn_js = base_js(NONNULL_U64, false);
            nn_js.transparent = Some(mires_object::jir::types::TransparentField {
                field: 0,
                ty: RAW_U64,
            });
            nn_js.peeled = RAW_U64;
            nn_js.fields = nn_fields.clone();
            interns.intern_type(TypeDescriptor {
                id: NONNULL_U64,
                name: Some(nn_name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 200,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: nn_name,
                        fields: nn_fields,
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: nn_js,
            });
            interns
        };

        // 1. Accepted: `&[u64; 8] -> &[u64]` feeding `PtrMetadata`, `RawView([Deref])`,
        //    `Cast(PtrToPtr -> *const u64)`, `NonNull` (`Aggregate`/`Field`), `BinaryOp::Offset`,
        //    `BorrowView([Deref])`, `Deref`, `BorrowView([Deref, Index])`, and `slice_get_unchecked`.
        {
            let mut interns_raw = mk_iter_interns();
            let sym_sgu = interns_raw.intern_str("slice_get_unchecked");
            let sym_rvc = interns_raw.intern_str("read_via_copy");
            let interns = Arc::new(interns_raw);
            let ops = vec![
                // v2 = Cast(PointerCoercion, v0: &[u64; 8] -> &[u64])
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: REF_ARR8,
                        to: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                // v3 = PtrMetadata(v2)
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v: ValueId(2),
                        ty: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                // v4 = RawView(v2, [Deref]) -> *const [u64]
                Op {
                    result: Some(ValueId(4)),
                    kind: OpKind::RawView {
                        root: Root::Value(ValueId(2)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    origin: OriginId(0),
                },
                // v5 = Cast(PtrToPtr, v4 -> *const u64)
                Op {
                    result: Some(ValueId(5)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(4),
                        from: RAW_SLICE_U64,
                        to: RAW_U64,
                    },
                    origin: OriginId(0),
                },
                // v6 = Aggregate(NonNull<u64>, [v5])
                Op {
                    result: Some(ValueId(6)),
                    kind: OpKind::Aggregate {
                        ty: NONNULL_U64,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(5)],
                    },
                    origin: OriginId(0),
                },
                // v7 = Field(v6, 0) -> *const u64
                Op {
                    result: Some(ValueId(7)),
                    kind: OpKind::Field {
                        base: ValueId(6),
                        variant: None,
                        field: 0,
                    },
                    origin: OriginId(0),
                },
                // v8 = Binary(Offset, v7, v1: usize) -> *const u64
                Op {
                    result: Some(ValueId(8)),
                    kind: OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(7),
                        r: ValueId(1),
                        ty: RAW_U64,
                    },
                    origin: OriginId(0),
                },
                // v9 = BorrowView(v8, [Deref], mutable: false) -> &u64
                Op {
                    result: Some(ValueId(9)),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(8)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    origin: OriginId(0),
                },
                // v10 = Deref(v9) -> u64
                Op {
                    result: Some(ValueId(10)),
                    kind: OpKind::Deref(ValueId(9)),
                    origin: OriginId(0),
                },
                // v11 = Intrinsic("slice_get_unchecked", [v2, v1]) -> *const u64
                Op {
                    result: Some(ValueId(11)),
                    kind: OpKind::Intrinsic {
                        name: sym_sgu,
                        types: vec![U64],
                        fallback: None,
                        args: vec![ValueId(2), ValueId(1)],
                        track_caller: CallerLocation::None,
                    },
                    origin: OriginId(0),
                },
                // v12 = Intrinsic("read_via_copy", [v11]) -> u64
                Op {
                    result: Some(ValueId(12)),
                    kind: OpKind::Intrinsic {
                        name: sym_rvc,
                        types: vec![U64],
                        fallback: None,
                        args: vec![ValueId(11)],
                        track_caller: CallerLocation::None,
                    },
                    origin: OriginId(0),
                },
            ];
            let values = vec![
                REF_ARR8,      // 0
                USIZE,         // 1
                REF_SLICE_U64, // 2
                USIZE,         // 3
                RAW_SLICE_U64, // 4
                RAW_U64,       // 5
                NONNULL_U64,   // 6
                RAW_U64,       // 7
                RAW_U64,       // 8
                REF_U64,       // 9
                U64,           // 10
                RAW_U64,       // 11
                U64,           // 12
            ];
            let (n, item, func) = mk_fn_item(
                "readonly_slice_iter",
                21,
                interns.clone(),
                vec![REF_ARR8, USIZE],
                UNIT,
                false,
                ops,
                values,
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                plan.contains(&interns.types, ARR_U64_8),
                "local read-only slice iter coercion must commit ARR_U64_8"
            );
        }

        // 2. Rejected: mutable `&mut [u64; 8] -> &mut [u64]` slice indexing must fail closed!
        {
            let interns = Arc::new(mk_iter_interns());
            let ops = vec![
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: MUT_ARR8,
                        to: MUT_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(2)),
                        path: vec![Proj::Deref, Proj::Index(ValueId(1))],
                        mutable: false,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(4)),
                    kind: OpKind::Deref(ValueId(3)),
                    origin: OriginId(0),
                },
            ];
            let values = vec![MUT_ARR8, USIZE, MUT_SLICE_U64, REF_U64, U64];
            let (n, item, func) = mk_fn_item(
                "mut_slice_coerce",
                22,
                interns.clone(),
                vec![MUT_ARR8, USIZE],
                UNIT,
                false,
                ops,
                values,
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                !plan.contains(&interns.types, ARR_U64_8),
                "&mut [u64] slice coercion must be rejected"
            );
        }

        // 3. Rejected: writing through `*mut u64` derived from `&[u64; 8] -> &[u64]` fails closed!
        {
            let interns = Arc::new(mk_iter_interns());
            let ops = vec![
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: REF_ARR8,
                        to: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: REF_SLICE_U64,
                        to: MUT_RAW_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::StoreThrough {
                        ptr: ValueId(3),
                        v: ValueId(1),
                    },
                    origin: OriginId(0),
                },
            ];
            let values = vec![REF_ARR8, U64, REF_SLICE_U64, MUT_RAW_U64];
            let (n, item, func) = mk_fn_item(
                "store_through_coerced",
                23,
                interns.clone(),
                vec![REF_ARR8, U64],
                UNIT,
                false,
                ops,
                values,
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                !plan.contains(&interns.types, ARR_U64_8),
                "StoreThrough on coerced slice element pointer must be rejected"
            );
        }

        // 4. Rejected: escaping `*const u64` derived from `&[u64; 8] -> &[u64]` into a call!
        {
            let mut interns_raw = mk_iter_interns();
            let sink_sym = interns_raw.intern_str("consume_raw_u64");
            let interns = Arc::new(interns_raw);
            let ops = vec![
                Op {
                    result: Some(ValueId(1)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: REF_ARR8,
                        to: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: REF_SLICE_U64,
                        to: RAW_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 7,
                                    local_hash: 299,
                                },
                                instantiation: 0,
                            },
                            link_name: sink_sym,
                        },
                        args: vec![ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    origin: OriginId(0),
                },
            ];
            let values = vec![REF_ARR8, REF_SLICE_U64, RAW_U64];
            let (n, item, func) = mk_fn_item(
                "escaping_raw_ptr",
                24,
                interns.clone(),
                vec![REF_ARR8],
                UNIT,
                false,
                ops,
                values,
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                !plan.contains(&interns.types, ARR_U64_8),
                "escaping element pointer from coerced slice must be rejected"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "multi-case fixture exercising Rules A1-A4 (Zip/Iter wrappers, ptr_offset_from_unsigned, stepped offset, Phi, PointerCoercion, Deref purity, and fail-closed cases)"
    )]
    fn flat_i64_array_accepts_zip_iter_wrappers_and_rejects_escaping_or_cross_slice_uses() {
        use mires_jir_ssa::repr::SwitchCase;
        use mires_object::jir::semantic::DirectItemRef;

        const BOOL: TypeId = TypeId(70);
        const RAW_SLICE_U64: TypeId = TypeId(71);
        const RAW_U64: TypeId = TypeId(72);
        const NONNULL_U64: TypeId = TypeId(73);
        const ITER_U64: TypeId = TypeId(74);
        const MUT_ITER_U64: TypeId = TypeId(75);
        const MUT_NONNULL_U64: TypeId = TypeId(76);
        const ZIP_U64: TypeId = TypeId(77);
        const REF_MUT_STATE: TypeId = TypeId(78);
        const CLOSURE_ENV: TypeId = TypeId(79);

        let mk_zip_interns = || {
            let mut interns = base_interns();
            let nn_name = interns.intern_str("NonNull");
            let ptr_field = interns.intern_str("pointer");
            let iter_name = interns.intern_str("SliceIter");
            let f_ptr = interns.intern_str("ptr");
            let f_end = interns.intern_str("end_or_len");
            let zip_name = interns.intern_str("ZipIter");
            let f_a = interns.intern_str("a");
            let f_b = interns.intern_str("b");
            let f_idx = interns.intern_str("index");
            let f_len = interns.intern_str("len");
            let env_name = interns.intern_str("ClosureEnv");
            let f_upvar = interns.intern_str("upvar0");

            interns.intern_type(TypeDescriptor {
                id: BOOL,
                name: None,
                kind: TypeKind::Bool,
                layout: LayoutFacts::sized(1, NonZeroU64::new(1).unwrap()),
                js: base_js(BOOL, false),
            });
            interns.intern_type(mk_raw(RAW_SLICE_U64, SLICE_U64, false));
            interns.intern_type(mk_raw(RAW_U64, U64, false));

            let nn_fields = vec![FieldDescriptor {
                key: FieldKey::Name(ptr_field),
                ty: RAW_U64,
                offset: 0,
            }];
            let mut nn_js = base_js(NONNULL_U64, false);
            nn_js.transparent = Some(mires_object::jir::types::TransparentField {
                field: 0,
                ty: RAW_U64,
            });
            nn_js.peeled = RAW_U64;
            nn_js.fields = nn_fields.clone();
            interns.intern_type(TypeDescriptor {
                id: NONNULL_U64,
                name: Some(nn_name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 300,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: nn_name,
                        fields: nn_fields,
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: nn_js,
            });

            let iter_fields = vec![
                FieldDescriptor {
                    key: FieldKey::Name(f_ptr),
                    ty: NONNULL_U64,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(f_end),
                    ty: RAW_U64,
                    offset: 4,
                },
            ];
            let mut iter_js = base_js(ITER_U64, true);
            iter_js.fields = iter_fields.clone();
            interns.intern_type(TypeDescriptor {
                id: ITER_U64,
                name: Some(iter_name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 301,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: iter_name,
                        fields: iter_fields,
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
                js: iter_js,
            });
            interns.intern_type(mk_ref(MUT_ITER_U64, ITER_U64, true, PointerForm::Thin));
            interns.intern_type(mk_ref(
                MUT_NONNULL_U64,
                NONNULL_U64,
                true,
                PointerForm::Slot,
            ));

            let zip_fields = vec![
                FieldDescriptor {
                    key: FieldKey::Name(f_a),
                    ty: ITER_U64,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(f_b),
                    ty: ITER_U64,
                    offset: 8,
                },
                FieldDescriptor {
                    key: FieldKey::Name(f_idx),
                    ty: USIZE,
                    offset: 16,
                },
                FieldDescriptor {
                    key: FieldKey::Name(f_len),
                    ty: USIZE,
                    offset: 20,
                },
            ];
            let mut zip_js = base_js(ZIP_U64, true);
            zip_js.fields = zip_fields.clone();
            interns.intern_type(TypeDescriptor {
                id: ZIP_U64,
                name: Some(zip_name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 302,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: zip_name,
                        fields: zip_fields,
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(24, NonZeroU64::new(4).unwrap()),
                js: zip_js,
            });

            interns.intern_type(mk_ref(
                REF_MUT_STATE,
                MUT_STATE_STRUCT,
                false,
                PointerForm::Slot,
            ));
            let env_fields = vec![FieldDescriptor {
                key: FieldKey::Name(f_upvar),
                ty: REF_MUT_STATE,
                offset: 0,
            }];
            let mut env_js = base_js(CLOSURE_ENV, true);
            env_js.fields = env_fields.clone();
            interns.intern_type(TypeDescriptor {
                id: CLOSURE_ENV,
                name: Some(env_name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 303,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: env_name,
                        fields: env_fields,
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js: env_js,
            });
            interns
        };

        // 1. Accepted: struct-embedded `[u64; 8]` inside closure env (`Field -> Deref`),
        //    coerced to `&[u64]`, packed into `Iter` + `Zip`, `ptr_offset_from_unsigned`,
        //    loop Phi on `OffsetElemPtr`, `BinaryOp::Eq`, stepped `Offset`, `PointerCoercion`
        //    `&mut u64 -> &u64`, and `read_via_copy`/`write_via_move` on indexed elem ptr.
        {
            let mut interns_raw = mk_zip_interns();
            let sym_diff = interns_raw.intern_str("ptr_offset_from_unsigned");
            let sym_rvc = interns_raw.intern_str("read_via_copy");
            let sym_wvm = interns_raw.intern_str("write_via_move");
            let interns = Arc::new(interns_raw);

            // Values:
            // v0: ClosureEnv, v1: MUT_ARR8 (second array for zip.b), v2: USIZE (1)
            // v3: REF_MUT_STATE = Field(v0, 0)
            // v4: MUT_STATE_STRUCT = Deref(v3)
            // v5: MUT_ARR8 = BorrowView(v4, [Deref, Field(0)])
            // v6: REF_SLICE_U64 = Cast(PointerCoercion, v5 -> &[u64])
            // v7: USIZE = PtrMetadata(v6)
            // v8: RAW_SLICE_U64 = RawView(v6, [Deref])
            // v9: RAW_U64 = Cast(PtrToPtr, v8 -> *const u64)
            // v10: NONNULL_U64 = Aggregate(NonNull, [v9])
            // v11: RAW_U64 = Binary(Offset, v9, v7)  (end)
            // v12: ITER_U64 = Aggregate(Iter, [v10, v11])
            // v13: ZIP_U64 = Aggregate(Zip, [v12, v12, v2, v7]) (reuses v12 cleanly)
            // v14: ITER_U64 = Field(v13, 0)
            // v15: NONNULL_U64 = Field(v14, 0)
            // v16: RAW_U64 = Field(v14, 1)
            // v17: RAW_U64 = Field(v15, 0)
            // v18: USIZE = Intrinsic("ptr_offset_from_unsigned", [v16, v17])
            // v19: MUT_U64 = BorrowView(v5, [Deref, Index(v2)])
            // v20: REF_U64 = Cast(PointerCoercion, v19 -> &u64)
            // v21: U64 = Intrinsic("read_via_copy", [v20])
            // v22: UNIT = Intrinsic("write_via_move", [v19, v21])
            // Block 1 (loop header): param v23: RAW_U64
            // v24: BOOL = Binary(Eq, v23, v16)
            // v25: RAW_U64 = Binary(Offset, v23, v2)
            // v26: U64 = Deref(v23)
            let entry_ops = vec![
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::Field {
                        base: ValueId(0),
                        variant: None,
                        field: 0,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(4)),
                    kind: OpKind::Deref(ValueId(3)),
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(5)),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(4)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: ARR_U64_8,
                            },
                        ],
                        mutable: true,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(6)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(5),
                        from: MUT_ARR8,
                        to: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(7)),
                    kind: OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v: ValueId(6),
                        ty: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(8)),
                    kind: OpKind::RawView {
                        root: Root::Value(ValueId(6)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(9)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(8),
                        from: RAW_SLICE_U64,
                        to: RAW_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(10)),
                    kind: OpKind::Aggregate {
                        ty: NONNULL_U64,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(9)],
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(11)),
                    kind: OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(9),
                        r: ValueId(7),
                        ty: RAW_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(12)),
                    kind: OpKind::Aggregate {
                        ty: ITER_U64,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(10), ValueId(11)],
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(13)),
                    kind: OpKind::Aggregate {
                        ty: ZIP_U64,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(12), ValueId(12), ValueId(2), ValueId(7)],
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(14)),
                    kind: OpKind::Field {
                        base: ValueId(13),
                        variant: None,
                        field: 0,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(15)),
                    kind: OpKind::Field {
                        base: ValueId(14),
                        variant: None,
                        field: 0,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(16)),
                    kind: OpKind::Field {
                        base: ValueId(14),
                        variant: None,
                        field: 1,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(17)),
                    kind: OpKind::Field {
                        base: ValueId(15),
                        variant: None,
                        field: 0,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(18)),
                    kind: OpKind::Intrinsic {
                        name: sym_diff,
                        types: vec![U64],
                        fallback: None,
                        args: vec![ValueId(16), ValueId(17)],
                        track_caller: CallerLocation::None,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(19)),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(5)),
                        path: vec![Proj::Deref, Proj::Index(ValueId(2))],
                        mutable: true,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(20)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(19),
                        from: MUT_U64,
                        to: REF_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(21)),
                    kind: OpKind::Intrinsic {
                        name: sym_rvc,
                        types: vec![U64],
                        fallback: None,
                        args: vec![ValueId(20)],
                        track_caller: CallerLocation::None,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(22)),
                    kind: OpKind::Intrinsic {
                        name: sym_wvm,
                        types: vec![U64],
                        fallback: None,
                        args: vec![ValueId(19), ValueId(21)],
                        track_caller: CallerLocation::None,
                    },
                    origin: OriginId(0),
                },
                // Direct PlacePrefix BorrowView rooted at `v4 = Deref(Field(v0, 0))` with 2
                // accesses (`Deref` + `StoreThrough`) exercising `is_pure_flat_ref_source` on `Deref`.
                Op {
                    result: Some(ValueId(27)),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(4)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: ARR_U64_8,
                            },
                            Proj::Index(ValueId(2)),
                        ],
                        mutable: true,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(28)),
                    kind: OpKind::Deref(ValueId(27)),
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::StoreThrough {
                        ptr: ValueId(27),
                        v: ValueId(28),
                    },
                    origin: OriginId(0),
                },
            ];
            let loop_ops = vec![
                Op {
                    result: Some(ValueId(24)),
                    kind: OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: ValueId(23),
                        r: ValueId(16),
                        ty: RAW_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(25)),
                    kind: OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(23),
                        r: ValueId(2),
                        ty: RAW_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(26)),
                    kind: OpKind::Deref(ValueId(23)),
                    origin: OriginId(0),
                },
            ];
            let values = vec![
                CLOSURE_ENV,      // 0
                MUT_ARR8,         // 1
                USIZE,            // 2
                REF_MUT_STATE,    // 3
                MUT_STATE_STRUCT, // 4
                MUT_ARR8,         // 5
                REF_SLICE_U64,    // 6
                USIZE,            // 7
                RAW_SLICE_U64,    // 8
                RAW_U64,          // 9
                NONNULL_U64,      // 10
                RAW_U64,          // 11
                ITER_U64,         // 12
                ZIP_U64,          // 13
                ITER_U64,         // 14
                NONNULL_U64,      // 15
                RAW_U64,          // 16
                RAW_U64,          // 17
                USIZE,            // 18
                MUT_U64,          // 19
                REF_U64,          // 20
                U64,              // 21
                UNIT,             // 22
                RAW_U64,          // 23 (loop param)
                BOOL,             // 24
                RAW_U64,          // 25
                U64,              // 26
                MUT_U64,          // 27
                U64,              // 28
            ];
            let (n, item, mut func) = mk_fn_item(
                "zip_iter_loop",
                31,
                interns.clone(),
                vec![CLOSURE_ENV, MUT_ARR8, USIZE],
                UNIT,
                false,
                entry_ops,
                values,
                Vec::new(),
            );
            func.blocks[RBlockId(0)].term =
                RTerm::Goto(BlockTarget::new(RBlockId(1), vec![ValueId(17)]));
            func.blocks.push(RBlock {
                params: vec![ValueId(23)],
                plain_ops: loop_ops,
                term: RTerm::Switch {
                    scrut: ValueId(24),
                    scrut_ty: BOOL,
                    cases: vec![SwitchCase::bare(1, RBlockId(2))],
                    default: BlockTarget::new(RBlockId(1), vec![ValueId(25)]),
                },
            });
            func.blocks.push(RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            });
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                plan.contains(&interns.types, ARR_U64_8),
                "Zip/Iter wrappers + ptr_offset_from_unsigned + stepped Offset + Phi + closure Deref must commit ARR_U64_8"
            );
        }

        // 2. Rejected: escaping `Iter` wrapper passed to a Call fails closed!
        {
            let mut interns_raw = mk_zip_interns();
            let sink_sym = interns_raw.intern_str("consume_iter");
            let interns = Arc::new(interns_raw);
            let ops = vec![
                Op {
                    result: Some(ValueId(1)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: REF_ARR8,
                        to: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: REF_SLICE_U64,
                        to: RAW_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::Aggregate {
                        ty: NONNULL_U64,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(2)],
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(4)),
                    kind: OpKind::Aggregate {
                        ty: ITER_U64,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(3), ValueId(2)],
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 7,
                                    local_hash: 399,
                                },
                                instantiation: 0,
                            },
                            link_name: sink_sym,
                        },
                        args: vec![ValueId(4)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    origin: OriginId(0),
                },
            ];
            let (n, item, func) = mk_fn_item(
                "escaping_iter_call",
                32,
                interns.clone(),
                vec![REF_ARR8],
                UNIT,
                false,
                ops,
                vec![REF_ARR8, REF_SLICE_U64, RAW_U64, NONNULL_U64, ITER_U64],
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                !plan.contains(&interns.types, ARR_U64_8),
                "escaping Iter wrapper to Call must fail closed"
            );
        }

        // 3. Rejected: non-`None` Drop on a cell holding an `Iter` wrapper fails closed!
        {
            let mut interns_raw = mk_zip_interns();
            let drop_sym = interns_raw.intern_str("drop_iter");
            let interns = Arc::new(interns_raw);
            let ops = vec![
                Op {
                    result: Some(ValueId(1)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: REF_ARR8,
                        to: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: REF_SLICE_U64,
                        to: RAW_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::Aggregate {
                        ty: NONNULL_U64,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(2)],
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(4)),
                    kind: OpKind::Aggregate {
                        ty: ITER_U64,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(3), ValueId(2)],
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::CellAlloc(CellId(0)),
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(4),
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::Drop {
                        root: Root::Cell(CellId(0)),
                        path: Vec::new(),
                        glue: DropGlue::Direct(DirectItemRef {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 7,
                                    local_hash: 400,
                                },
                                instantiation: 0,
                            },
                            link_name: drop_sym,
                        }),
                    },
                    origin: OriginId(0),
                },
            ];
            let (n, item, func) = mk_fn_item(
                "non_none_drop_wrapper",
                33,
                interns.clone(),
                vec![REF_ARR8],
                UNIT,
                false,
                ops,
                vec![REF_ARR8, REF_SLICE_U64, RAW_U64, NONNULL_U64, ITER_U64],
                vec![ITER_U64],
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                !plan.contains(&interns.types, ARR_U64_8),
                "non-None Drop on wrapper cell must fail closed"
            );
        }

        // 4. Rejected: cross-slice `ptr_offset_from_unsigned` (comparing with an external pointer)
        //    fails closed!
        {
            let mut interns_raw = mk_zip_interns();
            let sym_diff = interns_raw.intern_str("ptr_offset_from_unsigned");
            let interns = Arc::new(interns_raw);
            let ops = vec![
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: REF_ARR8,
                        to: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: REF_SLICE_U64,
                        to: RAW_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(4)),
                    kind: OpKind::Intrinsic {
                        name: sym_diff,
                        types: vec![U64],
                        fallback: None,
                        args: vec![ValueId(3), ValueId(1)],
                        track_caller: CallerLocation::None,
                    },
                    origin: OriginId(0),
                },
            ];
            let (n, item, func) = mk_fn_item(
                "cross_slice_ptr_diff",
                34,
                interns.clone(),
                vec![REF_ARR8, RAW_U64],
                UNIT,
                false,
                ops,
                vec![REF_ARR8, RAW_U64, REF_SLICE_U64, RAW_U64, USIZE],
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                !plan.contains(&interns.types, ARR_U64_8),
                "cross-slice ptr_offset_from_unsigned must fail closed"
            );
        }

        // 5. Rejected: returning `Iter` wrapper from function fails closed!
        {
            let interns = Arc::new(mk_zip_interns());
            let ops = vec![
                Op {
                    result: Some(ValueId(1)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: REF_ARR8,
                        to: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: REF_SLICE_U64,
                        to: RAW_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::Aggregate {
                        ty: NONNULL_U64,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(2)],
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(4)),
                    kind: OpKind::Aggregate {
                        ty: ITER_U64,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(3), ValueId(2)],
                    },
                    origin: OriginId(0),
                },
            ];
            let (n, item, mut func) = mk_fn_item(
                "return_iter_wrapper",
                35,
                interns.clone(),
                vec![REF_ARR8],
                ITER_U64,
                false,
                ops,
                vec![REF_ARR8, REF_SLICE_U64, RAW_U64, NONNULL_U64, ITER_U64],
                Vec::new(),
            );
            func.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(4)));
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                !plan.contains(&interns.types, ARR_U64_8),
                "returning Iter wrapper must fail closed"
            );
        }

        // 6. Accepted: mutable BorrowView of Iter cell (`&mut Iter -> &mut NonNull<u64>`) with
        //    Deref + StoreThrough inside loop stays closed and commits ARR_U64_8!
        {
            let interns = Arc::new(mk_zip_interns());
            let ops = vec![
                Op {
                    result: Some(ValueId(2)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: REF_ARR8,
                        to: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(3)),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: REF_SLICE_U64,
                        to: RAW_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(4)),
                    kind: OpKind::Aggregate {
                        ty: NONNULL_U64,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(3)],
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(5)),
                    kind: OpKind::Aggregate {
                        ty: ITER_U64,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(4), ValueId(3)],
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::CellAlloc(CellId(0)),
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(5),
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(6)),
                    kind: OpKind::BorrowView {
                        root: Root::Cell(CellId(0)),
                        path: Vec::new(),
                        mutable: true,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(7)),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(6)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: NONNULL_U64,
                            },
                        ],
                        mutable: true,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(8)),
                    kind: OpKind::Deref(ValueId(7)),
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(9)),
                    kind: OpKind::Field {
                        base: ValueId(8),
                        variant: None,
                        field: 0,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(10)),
                    kind: OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(9),
                        r: ValueId(1),
                        ty: RAW_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(11)),
                    kind: OpKind::Aggregate {
                        ty: NONNULL_U64,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(10)],
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::StoreThrough {
                        ptr: ValueId(7),
                        v: ValueId(11),
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(12)),
                    kind: OpKind::Deref(ValueId(9)),
                    origin: OriginId(0),
                },
            ];
            let values = vec![
                REF_ARR8,        // 0
                USIZE,           // 1
                REF_SLICE_U64,   // 2
                RAW_U64,         // 3
                NONNULL_U64,     // 4
                ITER_U64,        // 5
                MUT_ITER_U64,    // 6
                MUT_NONNULL_U64, // 7
                NONNULL_U64,     // 8
                RAW_U64,         // 9
                RAW_U64,         // 10
                NONNULL_U64,     // 11
                U64,             // 12
            ];
            let (n, item, func) = mk_fn_item(
                "mut_iter_cell_step",
                36,
                interns.clone(),
                vec![REF_ARR8, USIZE],
                UNIT,
                false,
                ops,
                values,
                vec![ITER_U64],
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                plan.contains(&interns.types, ARR_U64_8),
                "non-escaping mutable Iter cell with ptr field read/write must commit ARR_U64_8"
            );
        }
    }

    #[test]
    fn flat_i64_array_allows_maybe_uninit_array_assume_init_and_rejects_reverse_transmute() {
        const ARR_U64_16: TypeId = TypeId(80);
        const MANUALLY_DROP_U64: TypeId = TypeId(81);
        const MAYBE_UNINIT_U64: TypeId = TypeId(82);
        const ARR_MU_U64_16: TypeId = TypeId(83);

        let mk_mu_interns = || {
            let mut interns = base_interns();
            let md_name = interns.intern_str("ManuallyDrop");
            let mu_name = interns.intern_str("MaybeUninit");
            let f_uninit = interns.intern_str("uninit");
            let f_value = interns.intern_str("value");

            interns.intern_type(mk_arr(ARR_U64_16, U64, 16));

            let md_fields = vec![FieldDescriptor {
                key: FieldKey::Name(f_value),
                ty: U64,
                offset: 0,
            }];
            let mut md_js = base_js(MANUALLY_DROP_U64, false);
            md_js.transparent =
                Some(mires_object::jir::types::TransparentField { field: 0, ty: U64 });
            md_js.peeled = U64;
            md_js.fields = md_fields.clone();
            interns.intern_type(TypeDescriptor {
                id: MANUALLY_DROP_U64,
                name: Some(md_name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 500,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Struct {
                        name: md_name,
                        fields: md_fields,
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js: md_js,
            });

            let mu_fields = vec![
                FieldDescriptor {
                    key: FieldKey::Name(f_uninit),
                    ty: UNIT,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Name(f_value),
                    ty: MANUALLY_DROP_U64,
                    offset: 0,
                },
            ];
            let mut mu_js = base_js(MAYBE_UNINIT_U64, false);
            mu_js.transparent = Some(mires_object::jir::types::TransparentField {
                field: 1,
                ty: MANUALLY_DROP_U64,
            });
            mu_js.crosses_transparent_union = true;
            mu_js.peeled = U64;
            mu_js.fields = mu_fields.clone();
            interns.intern_type(TypeDescriptor {
                id: MAYBE_UNINIT_U64,
                name: Some(mu_name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 501,
                    },
                    args: Vec::new(),
                    kind: AdtKind::Union {
                        name: mu_name,
                        fields: mu_fields,
                    },
                    meta: AdtMeta::default(),
                },
                layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
                js: mu_js,
            });

            interns.intern_type(mk_arr(ARR_MU_U64_16, MAYBE_UNINIT_U64, 16));
            interns
        };

        // 1. Forward `[MaybeUninit<u64>; 16] -> [u64; 16]` via `assert_inhabited` +
        //    `transmute_unchecked` commits ARR_U64_16!
        {
            let mut interns_raw = mk_mu_interns();
            let sym_assert = interns_raw.intern_str("assert_inhabited");
            let sym_tu = interns_raw.intern_str("transmute_unchecked");
            let interns = Arc::new(interns_raw);
            let ops = vec![
                Op {
                    result: None,
                    kind: OpKind::Intrinsic {
                        name: sym_assert,
                        types: vec![ARR_U64_16],
                        fallback: None,
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: Some(ValueId(1)),
                    kind: OpKind::Intrinsic {
                        name: sym_tu,
                        types: vec![ARR_MU_U64_16, ARR_U64_16],
                        fallback: None,
                        args: vec![ValueId(0)],
                        track_caller: CallerLocation::None,
                    },
                    origin: OriginId(0),
                },
            ];
            let (n, item, func) = mk_fn_item(
                "from_fn_assume_init",
                41,
                interns.clone(),
                vec![ARR_MU_U64_16],
                ARR_U64_16,
                false,
                ops,
                vec![ARR_MU_U64_16, ARR_U64_16],
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                plan.contains(&interns.types, ARR_U64_16),
                "core::array::from_fn [MaybeUninit<u64>; 16] -> [u64; 16] must commit ARR_U64_16"
            );
            let info = plan.info(&interns.types, ARR_U64_16).unwrap();
            assert!(is_maybe_uninit_array_of(
                &interns.types,
                ARR_MU_U64_16,
                info
            ));
            assert!(!is_maybe_uninit_array_of(&interns.types, ARR_U64_16, info));
        }

        // 2. Reverse `[u64; 16] -> [MaybeUninit<u64>; 16]` transmute must still fail closed!
        {
            let interns = Arc::new(mk_mu_interns());
            let ops = vec![Op {
                result: Some(ValueId(1)),
                kind: OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(0),
                    from: ARR_U64_16,
                    to: ARR_MU_U64_16,
                },
                origin: OriginId(0),
            }];
            let (n, item, func) = mk_fn_item(
                "reverse_transmute",
                42,
                interns.clone(),
                vec![ARR_U64_16],
                ARR_MU_U64_16,
                false,
                ops,
                vec![ARR_U64_16, ARR_MU_U64_16],
                Vec::new(),
            );
            let plan = run_plan(vec![(n, item, Some(func))]);
            assert!(
                !plan.contains(&interns.types, ARR_U64_16),
                "reverse [u64; 16] -> [MaybeUninit<u64>; 16] transmute must fail closed"
            );
        }
    }

    #[test]
    fn post_o_ir_live_set_skips_dead_stale_refs_and_keeps_all_live_edges() {
        use mires_object::jir::semantic::{DirectItemRef, GlobalReference};

        let mut interns_raw = base_interns();
        let sym_sink = interns_raw.intern_str("consume_slice");
        let sym_bad = interns_raw.intern_str("bad_disqualifier");
        let sym_vt = interns_raw.intern_str("vtable$dummy");
        let interns = Arc::new(interns_raw);

        let bad_item_id = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 901,
            },
            instantiation: 0,
        };
        let bad_ref = DirectItemRef {
            item: bad_item_id,
            link_name: sym_bad,
        };
        let mk_bad_fn = || {
            let ops = vec![
                Op {
                    result: Some(ValueId(1)),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: REF_ARR8,
                        to: REF_SLICE_U64,
                    },
                    origin: OriginId(0),
                },
                Op {
                    result: None,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 7,
                                    local_hash: 999,
                                },
                                instantiation: 0,
                            },
                            link_name: sym_sink,
                        },
                        args: vec![ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    origin: OriginId(0),
                },
            ];
            mk_fn_item(
                "bad_disqualifier",
                901,
                interns.clone(),
                vec![REF_ARR8],
                UNIT,
                false,
                ops,
                vec![REF_ARR8, REF_SLICE_U64],
                Vec::new(),
            )
        };
        let mk_vtable_item = || {
            let vt_name = JsName::new("vtable$dummy".to_owned());
            let vt_id = ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: 902,
                },
                instantiation: 0,
            };
            let body = Body::Vtable(VtableBody {
                item: vt_id,
                concrete: U64,
                trait_ref: None,
                drop_in_place: None,
                size: 8,
                align: NonZeroU64::new(8).unwrap(),
                methods: vec![VtableMethod::Method(bad_ref)],
            });
            let summary = ItemSummary::synthetic_available(vt_name.clone(), Some(vt_id))
                .with_kind(ItemKind::Vtable)
                .with_linkage(Linkage::internal());
            let jir = LinkJir::from_decoded(
                summary,
                body,
                OriginTable::empty(mires_object::jir::StrId(0)),
                interns.clone(),
            );
            let mut refs = BTreeSet::new();
            refs.insert(JsName::new("bad_disqualifier".to_owned()));
            let item = LinkItem {
                name: vt_name.clone(),
                kind: ItemKind::Vtable,
                js: String::new(),
                refs,
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "vtable$dummy".to_owned(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            };
            (vt_name, item)
        };

        let eval = |root_ops: Vec<Op>,
                    root_values: Vec<TypeId>,
                    root_cells: Vec<TypeId>,
                    include_vtable: bool| {
            let (root_name, mut root_item, root_func) = mk_fn_item(
                "entry_root",
                900,
                interns.clone(),
                Vec::new(),
                UNIT,
                true,
                root_ops,
                root_values,
                root_cells,
            );
            let (bad_name, bad_item, bad_func) = mk_bad_fn();
            // Stale pre-O `item.refs` always points to `bad_disqualifier`!
            root_item.refs.insert(bad_name.clone());
            let mut table =
                BTreeMap::from([(root_name.clone(), root_item), (bad_name.clone(), bad_item)]);
            let funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::from([
                (root_name.clone(), Ok(root_func)),
                (bad_name.clone(), Ok(bad_func)),
            ]);
            let mut live = BTreeSet::from([root_name, bad_name.clone()]);
            if include_vtable {
                let (vt_name, vt_item) = mk_vtable_item();
                live.insert(vt_name.clone());
                table.insert(vt_name, vt_item);
            }
            let repr_bodies: BTreeMap<JsName, NativeBody> = BTreeMap::new();
            let opts = Opts::default();
            let unfiltered = FlatI64ArrayPlan::analyze(&table, &funcs, &repr_bodies, &live, &opts);
            let post_o_live =
                compute_post_o_ir_live_set(&table, &funcs, &repr_bodies, &live, &opts);
            let filtered =
                FlatI64ArrayPlan::analyze(&table, &funcs, &repr_bodies, &post_o_live, &opts);
            (unfiltered, post_o_live, filtered, bad_name)
        };

        // 1. Dead post-O function (referenced ONLY in stale `item.refs`) does NOT disqualify!
        let (unfiltered, post_o_live, filtered, bad_name) =
            eval(Vec::new(), Vec::new(), Vec::new(), false);
        assert!(!unfiltered.contains(&interns.types, ARR_U64_8));
        assert!(!post_o_live.contains(&bad_name));
        assert!(filtered.contains(&interns.types, ARR_U64_8));

        // 2. Live via `ConstTree::Global` (fn pointer) MUST remain live and disqualify.
        let global_ops = vec![Op::value(
            ValueId(0),
            OriginId(0),
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Function(bad_ref),
                offset: 0,
            }),
        )];
        let (_, post_o_live, filtered, bad_name) = eval(global_ops, vec![UNIT], Vec::new(), false);
        assert!(post_o_live.contains(&bad_name) && !filtered.contains(&interns.types, ARR_U64_8));

        // 3. Live via `ConstTree::Dyn` -> `VtableBody` method MUST remain live and disqualify.
        let dyn_ops = vec![Op::value(
            ValueId(0),
            OriginId(0),
            OpKind::Const(ConstTree::Dyn {
                data: Box::new(ConstTree::Unit),
                concrete: U64,
                vtable: sym_vt,
            }),
        )];
        let (_, post_o_live, filtered, bad_name) = eval(dyn_ops, vec![UNIT], Vec::new(), true);
        assert!(post_o_live.contains(&bad_name) && !filtered.contains(&interns.types, ARR_U64_8));

        // 4. Live via direct `OpKind::Call` MUST remain live and disqualify.
        let call_ops = vec![Op::effect(
            OriginId(0),
            OpKind::Call {
                callee: RCallee::Direct {
                    item: bad_item_id,
                    link_name: sym_bad,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        )];
        let (_, post_o_live, filtered, bad_name) = eval(call_ops, Vec::new(), Vec::new(), false);
        assert!(post_o_live.contains(&bad_name) && !filtered.contains(&interns.types, ARR_U64_8));

        // 5. Live via `OpKind::Drop { glue: DropGlue::Direct(..) }` MUST remain live and disqualify.
        let drop_ops = vec![
            Op::effect(OriginId(0), OpKind::CellAlloc(CellId(0))),
            Op::effect(
                OriginId(0),
                OpKind::Drop {
                    root: Root::Cell(CellId(0)),
                    path: Vec::new(),
                    glue: DropGlue::Direct(bad_ref),
                },
            ),
        ];
        let (_, post_o_live, filtered, bad_name) = eval(drop_ops, Vec::new(), vec![U64], false);
        assert!(post_o_live.contains(&bad_name) && !filtered.contains(&interns.types, ARR_U64_8));
    }
}
