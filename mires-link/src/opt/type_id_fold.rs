//! Always-on compile-time `TypeId::of` constant folding and dead-branch pruning.
//!
//! Crates such as `nalgebra` (`SVD::use_special_always_ordered_svd2`, `blas_uninit`, `Dim::is`,
//! `Matrix::try_cast_ref`) use `if TypeId::of::<A>() == TypeId::of::<B>()` to guard type-specific
//! `transmute_copy` / pointer casts whose inactive branch is statically dead for the monomorphized
//! types. Neither rustc MIR const-prop (because `GlobalAlloc::TypeId` carries pointer provenance)
//! nor per-function dev lowering folds these comparisons, leaving dead transmutes and invalid
//! pointer casts live in the CFG.
//!
//! This Stage A pass runs unconditionally across `dev`, `release-size`, and `release-speed` right
//! after `build_funcs` (before `str_provenance`, `byte_views`, `heap`, and JS lowering):
//! 1. Summarizes strictly pure, effect-free 0-arg functions returning a constant `TypeId` (such as
//!    `core::any::TypeId::of::<T>()`) or constant `bool` (such as `Dim::is::<D>()` and
//!    `SVD::use_special_always_ordered_svd2()`).
//! 2. Folds `core::intrinsics::type_id_eq`, `<TypeId as PartialEq>::eq`/`ne`, `Transmute` from a
//!    constant `TypeId` to `u128`, and boolean/integer comparisons over folded constants (both in
//!    `plain_ops` and inside `RTerm::Invoke`).
//! 3. Runs `dce::prune_constant_cfg` whenever a function changes, deleting dead branches and their
//!    unreachable transmutes/callees while keeping every reachable invalid cast fail-closed.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use mires_jir_ssa::repr::{
    Carrier, CellId, Dominators, Func, FuncStage, Op, OpKind, RBlockId, RCallee, RTerm, Root,
    ValueId, VerifiedFunc,
};
use mires_object::item::ItemKind;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, DropGlue,
    GlobalReference, Rvalue, StandardOperation, StatementKind, UnaryOp, VtableMethod,
};
use mires_object::jir::summary::ThinSummaryKind;
use mires_object::jir::types::{
    AdtKind, IntWidth, RepresentationCandidate, TypeId, TypeKind, TypeTable,
};

use crate::item::{JsName, LinkItem};
use crate::opt::dce;
use crate::ptr_key::TypeTableKey;

/// Maximum whole-program bottom-up fixpoint rounds for pure 0-arg `TypeId` / `bool` summaries.
const MAX_WHOLE_PROGRAM_ROUNDS: usize = 6;

/// Maximum per-function local constant propagation rounds.
const MAX_LOCAL_ROUNDS: usize = 8;

/// Extracts `(type_id, 128_bit_hash)` from a constant `TypeId` tree.
///
/// Matches `core::any::TypeId`'s representation as nested single-field aggregates around 4
/// pointer-sized words — either all 4 carrying `GlobalReference::Type(ty)` provenance (rustc
/// <= 1.99) or `GlobalReference::Type(ty)` on word 0 followed by raw `ConstTree::Address` hash
/// words on words 1..4 (rustc 1.102+) — as well as a direct single `GlobalReference::Type(ty)`
/// leaf.
pub(crate) fn extract_const_type_id(tree: &ConstTree) -> Option<(TypeId, u128)> {
    let mut cur = tree;
    loop {
        match cur {
            ConstTree::Global {
                target: GlobalReference::Type(ty),
                ..
            } => return Some((*ty, ty.0)),
            ConstTree::Aggregate(fields) if fields.len() == 1 => {
                cur = &fields[0];
            }
            ConstTree::Variant { fields, .. } if fields.len() == 1 => {
                cur = &fields[0];
            }
            ConstTree::Aggregate(fields) if fields.len() == 4 => {
                let mut target_ty: Option<TypeId> = None;
                let mut bits = 0u128;
                for (i, field) in fields.iter().enumerate() {
                    let offset = match field {
                        ConstTree::Global {
                            target: GlobalReference::Type(ty),
                            offset,
                        } => {
                            if let Some(prev) = target_ty {
                                if prev != *ty {
                                    return None;
                                }
                            } else {
                                target_ty = Some(*ty);
                            }
                            *offset
                        }
                        ConstTree::Address(offset) if i > 0 && target_ty.is_some() => *offset,
                        _ => return None,
                    };
                    bits |= u128::from(offset as u32) << (i * 32);
                }
                return Some((target_ty?, bits));
            }
            _ => return None,
        }
    }
}

/// Extracts `(type_id, 128_bit_hash)` from a promoted constant reference `&TypeId`.
fn extract_const_type_id_ref(tree: &ConstTree) -> Option<(TypeId, u128)> {
    match tree {
        ConstTree::Reference(inner) => extract_const_type_id(inner),
        _ => None,
    }
}

/// Returns `true` if `tree` contains any `GlobalReference::Type(_)` chunk.
fn const_tree_has_type_id(tree: &ConstTree) -> bool {
    match tree {
        ConstTree::Global {
            target: GlobalReference::Type(_),
            ..
        } => true,
        ConstTree::Reference(inner) => const_tree_has_type_id(inner),
        ConstTree::Aggregate(fields) | ConstTree::Variant { fields, .. } => {
            fields.iter().any(const_tree_has_type_id)
        }
        _ => false,
    }
}

/// Fast-path scan: returns `true` only if `func` mentions a `TypeId` constant, intrinsic,
/// `core` `TypeId` comparison helper, or any summarized `TypeId`/`bool` helper.
fn func_mentions_type_id(
    func: &Func,
    table: &BTreeMap<JsName, LinkItem>,
    interns: &Interns,
    const_type_id_fns: &BTreeMap<JsName, (TypeId, u128)>,
    const_bool_fns: &BTreeMap<JsName, bool>,
) -> bool {
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Const(tree) if const_tree_has_type_id(tree) => return true,
                OpKind::Intrinsic { name, .. }
                    if matches!(interns.str(*name), Some("type_id" | "type_id_eq")) =>
                {
                    return true;
                }
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic,
                    ..
                } => {
                    if let Some(callee_name) = interns.str(*link_name) {
                        if const_type_id_fns.contains_key(callee_name)
                            || const_bool_fns.contains_key(callee_name)
                            || classify_core_type_id_cmp(semantic, table, callee_name).is_some()
                        {
                            return true;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Configuration governing `dyn core::any::Any::type_id` -> `OpKind::VtableEq` folding.
#[derive(Clone, Copy)]
pub(crate) struct AnyVtableFoldConfig<'a> {
    /// Whether `fat_region` (`$fstr` vtable cloning) may still run (or global `fat_str` is
    /// active). When `false`, no `$fstr` vtable split can occur, so `&str`-carrying concrete
    /// types and undecoded `ThinSummaryKind::Vtable` items retain a single unique `dyn Any`
    /// vtable.
    pub(crate) may_split_fstr_vtables: bool,
    /// Whole-program live vtable set when `live` is scoped to a partition's function set
    /// (`ThinLTO` Phase O). When `None`, falls back to checking `live.contains(name)`.
    pub(crate) live_vtables: Option<&'a BTreeSet<JsName>>,
    /// Whole-program `ItemIndex` for authenticating `core` crate IDs when `core` items in
    /// `table` are `SummaryOnly`/`Encoded` under ThinLTO.
    pub(crate) items: Option<&'a crate::lower::js::host::ItemIndex>,
}

impl Default for AnyVtableFoldConfig<'_> {
    fn default() -> Self {
        Self {
            may_split_fstr_vtables: true,
            live_vtables: None,
            items: None,
        }
    }
}

/// Lazily clones a function's [`Interns`] only when a cross-CGU `VtableEq` rewrite needs to
/// intern a vtable symbol absent from the caller's original string table.
struct CowInterns<'a> {
    base: &'a Interns,
    owned: Option<Interns>,
    allow_mutate: bool,
}

impl<'a> CowInterns<'a> {
    const fn new(base: &'a Interns, allow_mutate: bool) -> Self {
        Self {
            base,
            owned: None,
            allow_mutate,
        }
    }

    fn as_ref(&self) -> &Interns {
        self.owned.as_ref().unwrap_or(self.base)
    }

    fn resolve_or_intern_str(&mut self, s: &str) -> Option<mires_object::jir::interns::StrId> {
        if let Some(id) = self.as_ref().str_id(s) {
            return Some(id);
        }
        if !self.allow_mutate {
            return None;
        }
        let ins = self.owned.get_or_insert_with(|| self.base.clone());
        Some(ins.intern_str(s))
    }

    fn into_owned(self) -> Option<Interns> {
        self.owned
    }
}

fn resolve_func_interns<'a>(
    name: &JsName,
    table: &'a BTreeMap<JsName, LinkItem>,
    part_interns: Option<&'a BTreeMap<JsName, Arc<Interns>>>,
) -> Option<&'a Interns> {
    part_interns
        .and_then(|map| map.get(name).map(Arc::as_ref))
        .or_else(|| table.get(name).and_then(|it| it.jir.interns()))
}

/// Fast-path scan: returns `true` only if at least one live function mentions a `TypeId` constant,
/// intrinsic, or `core` `TypeId` comparison helper.
fn program_uses_type_id<S>(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, crate::jir::decline::Decline>>,
    part_interns: Option<&BTreeMap<JsName, Arc<Interns>>>,
) -> bool {
    let empty_tid = BTreeMap::new();
    let empty_bool = BTreeMap::new();
    for name in live {
        let Some(Ok(func)) = funcs.get(name) else {
            continue;
        };
        let Some(interns) = resolve_func_interns(name, table, part_interns) else {
            continue;
        };
        if func_mentions_type_id(func, table, interns, &empty_tid, &empty_bool) {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CoreTypeIdCmp {
    /// `core::intrinsics::type_id_eq(a: TypeId, b: TypeId) -> bool`
    ValEq,
    /// `<core::any::TypeId as core::cmp::PartialEq>::eq(&a, &b) -> bool`
    RefEq,
    /// `<core::any::TypeId as core::cmp::PartialEq>::ne(&a, &b) -> bool`
    RefNe,
}

/// Identifies `core`'s `TypeId` equality helpers strictly from canonical rustc-emitted
/// [`StandardOperation`] tags on the call site or callee body (zero `debug_path` or crate-name
/// substring matching).
fn classify_core_type_id_cmp(
    semantic: &CallSemantic,
    table: &BTreeMap<JsName, LinkItem>,
    link_name: &str,
) -> Option<CoreTypeIdCmp> {
    let op = semantic
        .standard()
        .or_else(|| match table.get(link_name)?.jir.semantic()? {
            BodySemantic::Standard(op) => Some(op),
            _ => None,
        })?;
    match op {
        StandardOperation::TypeIdEq => Some(CoreTypeIdCmp::ValEq),
        StandardOperation::TypeIdPartialEq => Some(CoreTypeIdCmp::RefEq),
        StandardOperation::TypeIdPartialNe => Some(CoreTypeIdCmp::RefNe),
        _ => None,
    }
}

/// Identifies local cells that are written at most once and never mutably borrowed or raw-viewed.
fn collect_immutable_single_write_cells(func: &Func) -> BTreeSet<CellId> {
    let mut writes: BTreeMap<CellId, usize> = BTreeMap::new();
    let mut disqualified: BTreeSet<CellId> = BTreeSet::new();
    for block in &func.blocks {
        for op in block.all_ops() {
            match &op.kind {
                OpKind::CellStore { cell, .. } => {
                    *writes.entry(*cell).or_default() += 1;
                }
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    mutable: true,
                    ..
                }
                | OpKind::RawView {
                    root: Root::Cell(cell),
                    ..
                } => {
                    disqualified.insert(*cell);
                }
                _ => {}
            }
        }
    }
    writes
        .into_iter()
        .filter_map(|(cell, count)| (count == 1 && !disqualified.contains(&cell)).then_some(cell))
        .collect()
}

/// Vtable slot index of `core::any::Any::type_id(&self) -> TypeId` (first method after the
/// 3-slot `[drop, size, align]` header).
const ANY_TYPE_ID_VTABLE_SLOT: u32 = 3;

/// Strictly authenticates `core::any::Any` trait `DefinitionId`s in `table`.
///
/// Rejects user-defined `trait Any` (even in a crate compiled with `--crate-name core`) by
/// anchoring `core` crate IDs exclusively to rustc-tagged standard/diagnostic items (`StdCrateIndex`
/// `auth_core` + `RefCell*` lang/diagnostic items) and verifying either a vtable whose sole method
/// is `core::any::Any::type_id` in an authenticated `core` crate or a `TypeDescriptor` in an
/// authenticated `core` crate named `"dyn core::any::Any"` (or `"dyn core::any::Any + ..."`).
fn is_auth_core_refcell_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::RefCellNew
            | StandardOperation::RefCellBorrow
            | StandardOperation::RefCellBorrowMut
            | StandardOperation::RefCellIntoInner
            | StandardOperation::RefCellGetMut
            | StandardOperation::RefCellReplace
            | StandardOperation::RefCellRefDeref
            | StandardOperation::RefCellRefMutDeref
            | StandardOperation::RefCellRefMutDerefMut
    )
}

fn authenticate_core_any_principals(
    table: &BTreeMap<JsName, LinkItem>,
    extra_items: Option<&crate::lower::js::host::ItemIndex>,
    part_interns: Option<&BTreeMap<JsName, Arc<Interns>>>,
) -> BTreeSet<DefinitionId> {
    let std_idx = crate::analysis::std_index::StdCrateIndex::discover(table);
    let mut auth_core = std_idx.auth_core;
    let mut seen_tables: HashSet<TypeTableKey<'_>> = HashSet::new();

    if let Some(items) = extra_items {
        for (item_id, entry) in items {
            if entry.standard.is_some_and(|op| {
                crate::analysis::std_index::is_core_std_op(op) || is_auth_core_refcell_op(op)
            }) {
                auth_core.insert(item_id.definition.crate_id);
            }
        }
    }

    for item in table.values() {
        if let Some(body_ref) = item.jir.body_ref() {
            if let Some(BodySemantic::Standard(op)) = body_ref.semantic() {
                if is_auth_core_refcell_op(op) {
                    auth_core.insert(body_ref.item().definition.crate_id);
                }
            }
        }
    }
    let all_interns = table.values().filter_map(|item| item.jir.interns()).chain(
        part_interns
            .into_iter()
            .flat_map(|map| map.values().map(Arc::as_ref)),
    );
    for interns in all_interns {
        if seen_tables.insert(TypeTableKey::new(&interns.types)) {
            for desc in interns.types.iter() {
                if matches!(
                    desc.candidate(),
                    RepresentationCandidate::RefCell
                        | RepresentationCandidate::RefCellRef
                        | RepresentationCandidate::RefCellRefMut
                ) {
                    if let TypeKind::Adt { def, .. } = desc.kind {
                        auth_core.insert(def.crate_id);
                    }
                }
            }
        }
    }

    if auth_core.is_empty() {
        return BTreeSet::new();
    }

    let mut principals = BTreeSet::new();
    let mut seen_name_tables: HashSet<TypeTableKey<'_>> = HashSet::new();

    for item in table.values() {
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if item.kind == ItemKind::Vtable {
            if let Some(vt) = item.jir.body().and_then(Body::as_vtable) {
                if let Some(def) = vt.trait_def() {
                    if auth_core.contains(&def.crate_id) && vt.methods.len() == 1 {
                        if let VtableMethod::Method(target) = &vt.methods[0] {
                            if auth_core.contains(&target.item.definition.crate_id) {
                                if let Some(link) = interns.str(target.link_name) {
                                    if let Some(t_item) = table.get(link) {
                                        if let Some(t_interns) = t_item.jir.interns() {
                                            let (origin_crate, path) =
                                                crate::lower::semantic_ops::item_origin_info(
                                                    t_item, t_interns,
                                                );
                                            if origin_crate == "core"
                                                && path.contains("any::")
                                                && path.ends_with("::type_id")
                                            {
                                                principals.insert(def);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let all_interns = table.values().filter_map(|item| item.jir.interns()).chain(
        part_interns
            .into_iter()
            .flat_map(|map| map.values().map(Arc::as_ref)),
    );
    for interns in all_interns {
        if seen_name_tables.insert(TypeTableKey::new(&interns.types)) {
            for desc in interns.types.iter() {
                if let TypeKind::Dynamic {
                    principal: Some(key),
                    ..
                } = desc.kind
                {
                    let def = key.def;
                    if auth_core.contains(&def.crate_id) {
                        if let Some(name) = desc.name.and_then(|s| interns.str(s)) {
                            if name == "dyn core::any::Any"
                                || name.starts_with("dyn core::any::Any + ")
                            {
                                principals.insert(def);
                            }
                        }
                    }
                }
            }
        }
    }

    principals
}

/// Conservative check mirroring `analysis::str_provenance::region::ty_may_carry_str`: returns
/// `true` if `ty` may transitively carry a shared `&str` (or opaque `dyn` / `fn` pointer), in
/// which case `fat_region` may clone its vtable into a `$fstr` variant after Stage A.
fn ty_may_carry_str(table: &TypeTable, ty: TypeId) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![ty];
    while let Some(cur) = stack.pop() {
        let peeled = table.peeled(cur);
        if !seen.insert(peeled) {
            continue;
        }
        let Some(desc) = table.get(peeled) else {
            return true;
        };
        if matches!(
            desc.kind,
            TypeKind::Reference {
                pointee,
                mutable: false,
            } if matches!(
                table.get(table.peeled(pointee)).map(|d| &d.kind),
                Some(TypeKind::Str)
            )
        ) {
            return true;
        }
        match &desc.kind {
            TypeKind::Dynamic { .. } | TypeKind::FnPtr { .. } | TypeKind::Foreign(_) => {
                return true;
            }
            TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. } => {
                stack.push(*pointee);
            }
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Array { element, .. } | TypeKind::Slice(element) => {
                stack.push(*element);
            }
            TypeKind::Adt { args, kind, .. } => {
                if desc.candidate() != RepresentationCandidate::String {
                    stack.extend(args.iter().copied());
                    match kind {
                        AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                            stack.extend(fields.iter().map(|f| f.ty));
                        }
                        AdtKind::Enum { variants, .. } => {
                            for v in variants {
                                stack.extend(v.fields.iter().map(|f| f.ty));
                            }
                        }
                        AdtKind::Opaque => return true,
                    }
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
            }
            _ => {}
        }
    }
    false
}

/// Collects every `TypeKind::Dynamic` principal trait reachable inside `ty` (through references,
/// raw pointers, tuples, arrays, slices, ADTs and their generic arguments, and closures).
///
/// Returns `false` (fail closed) on unknown `TypeId`s, opaque ADTs, or excessive nesting depth.
fn collect_dyn_principals_in_ty(
    types: &TypeTable,
    ty: TypeId,
    out: &mut BTreeSet<DefinitionId>,
) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack = vec![ty];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        if visited.len() > 256 {
            return false;
        }
        let Some(desc) = types.get(cur) else {
            return false;
        };
        if desc.js.peeled != cur {
            stack.push(desc.js.peeled);
        }
        match &desc.kind {
            TypeKind::Dynamic {
                principal: Some(key),
                ..
            } => {
                out.insert(key.def);
            }
            TypeKind::Reference { pointee, .. }
            | TypeKind::RawPointer { pointee, .. }
            | TypeKind::Array {
                element: pointee, ..
            }
            | TypeKind::Slice(pointee)
            | TypeKind::Pattern(pointee) => {
                stack.push(*pointee);
            }
            TypeKind::Tuple(elems) => stack.extend(elems.iter().copied()),
            TypeKind::Adt { args, kind, .. } => {
                stack.extend(args.iter().copied());
                match kind {
                    AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                        stack.extend(fields.iter().map(|f| f.ty));
                    }
                    AdtKind::Enum { variants, .. } => {
                        for v in variants {
                            stack.extend(v.fields.iter().map(|f| f.ty));
                        }
                    }
                    AdtKind::Opaque => return false,
                }
            }
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                stack.extend(upvars.iter().copied());
            }
            TypeKind::Coroutine(coro) => {
                stack.extend(coro.upvars.iter().copied());
                stack.extend(coro.saved_locals.iter().map(|s| s.ty));
            }
            _ => {}
        }
    }
    true
}

fn record_dyn_upcast_disqualifications(
    types: &TypeTable,
    from_ty: TypeId,
    to_ty: TypeId,
    any_principals: &BTreeSet<DefinitionId>,
    disqualified: &mut BTreeSet<DefinitionId>,
) {
    let mut to_principals = BTreeSet::new();
    if !collect_dyn_principals_in_ty(types, to_ty, &mut to_principals) {
        disqualified.extend(any_principals.iter().copied());
        return;
    }
    let mut from_principals: Option<(bool, BTreeSet<DefinitionId>)> = None;
    for &p in &to_principals {
        if !any_principals.contains(&p) || disqualified.contains(&p) {
            continue;
        }
        let (from_ok, from_set) = from_principals.get_or_insert_with(|| {
            let mut set = BTreeSet::new();
            let ok = collect_dyn_principals_in_ty(types, from_ty, &mut set);
            (ok, set)
        });
        // Auto-trait stripping (`&(dyn Any + Send) -> &dyn Any`) shares the exact `Any` vtable;
        // any upcast from a distinct subtrait principal (`trait Shape: Any`, including multi-level
        // primary supertrait chains or secondary supertraits whose own primary supertrait is `Any`,
        // on `&dyn`, `&mut dyn`, `Box<dyn>`, `Rc<dyn>`, `Arc<dyn>`) can leave a subtrait vtable in
        // `$m`, which would make `a.$m === vt(C as dyn Any)` falsely return `false`.
        if !*from_ok || from_set.len() != 1 || !from_set.contains(&p) {
            disqualified.insert(p);
        }
    }
}

/// Returns every authenticated `core::any::Any` principal reachable as the target of a
/// cross-trait `CastKind::DynUpcast` (`dyn SubTrait -> dyn Any`) across `funcs` and decoded
/// functions in `table`.
fn collect_upcast_disqualified_any_principals<S>(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &BTreeMap<JsName, Result<VerifiedFunc<S>, crate::jir::decline::Decline>>,
    part_interns: Option<&BTreeMap<JsName, Arc<Interns>>>,
    any_principals: &BTreeSet<DefinitionId>,
) -> BTreeSet<DefinitionId> {
    let mut disqualified = BTreeSet::new();
    if any_principals.is_empty() {
        return disqualified;
    }
    for name in live {
        let Some(res) = funcs.get(name) else {
            continue;
        };
        let Ok(func) = res else {
            return any_principals.clone();
        };
        let Some(interns) = resolve_func_interns(name, table, part_interns) else {
            return any_principals.clone();
        };
        for block in &func.blocks {
            for op in block.all_ops() {
                if let OpKind::Cast {
                    kind: CastKind::DynUpcast { .. },
                    v,
                    to,
                    ..
                } = &op.kind
                {
                    let Some(from_ty) = func.values.get(*v).map(|d| d.ty) else {
                        return any_principals.clone();
                    };
                    record_dyn_upcast_disqualifications(
                        &interns.types,
                        from_ty,
                        *to,
                        any_principals,
                        &mut disqualified,
                    );
                }
            }
        }
    }
    for (name, item) in table {
        if item.kind != ItemKind::Fn || funcs.contains_key(name) {
            continue;
        }
        let Some(Body::Function(fn_body)) = item.jir.body() else {
            continue;
        };
        let Some(interns) = item.jir.interns() else {
            return any_principals.clone();
        };
        for block in &fn_body.blocks {
            for stmt in &block.statements {
                if let StatementKind::Assign {
                    value:
                        Rvalue::Cast {
                            kind: CastKind::DynUpcast { .. },
                            value,
                            result,
                        },
                    ..
                } = &stmt.kind
                {
                    record_dyn_upcast_disqualifications(
                        &interns.types,
                        value.ty,
                        *result,
                        any_principals,
                        &mut disqualified,
                    );
                }
            }
        }
    }
    disqualified
}

/// Maps exact `(concrete_ty, core::any::Any principal)` pairs to their unique live vtable symbol
/// name whenever it is provably unsplit by `fat_region` and uniquely inhabits `(concrete_ty, Any)`.
///
/// Fails closed (omits the entry or returns empty) on any opaque vtable, duplicate vtable for the
/// same `(concrete_ty, principal)`, live subtrait vtable for the same concrete type whose primary
/// slot-0 method equals `<C as Any>::type_id` (covers primary-supertrait `trait Shape: Any`
/// upcasts across ThinLTO partitions and const-evaluated `ConstTree::Dyn`), `$fstr` clone, or
/// (when `cfg.may_split_fstr_vtables` is true) `&str`-carrying concrete type or undecoded thin
/// vtable. When `!cfg.may_split_fstr_vtables`, neither `fat_region` nor `host_str_region` can
/// clone `dyn Any` vtables, so `&str`-carrying concrete types and single-method
/// `ThinSummaryKind::Vtable` summaries stay eligible. Never folds missing vtables to `false` so
/// ThinLTO partition-local subsets stay sound.
fn collect_unique_any_vtables(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    any_principals: &BTreeSet<DefinitionId>,
    cfg: AnyVtableFoldConfig<'_>,
) -> BTreeMap<(TypeId, DefinitionId), JsName> {
    if any_principals.is_empty() {
        return BTreeMap::new();
    }
    enum Slot {
        Unique { name: JsName, method0: JsName },
        Ambiguous,
    }
    let live_vts = cfg.live_vtables.unwrap_or(live);
    let mut entries: BTreeMap<(TypeId, DefinitionId), Slot> = BTreeMap::new();
    let mut other_live_vtable_m0: BTreeMap<TypeId, BTreeSet<JsName>> = BTreeMap::new();
    let mut poisoned_concretes: BTreeSet<TypeId> = BTreeSet::new();
    let mut record = |key: (TypeId, DefinitionId), name: &JsName, method0: Option<JsName>| {
        let Some(method0) = method0 else {
            entries.insert(key, Slot::Ambiguous);
            return;
        };
        match entries.get(&key) {
            None => {
                entries.insert(
                    key,
                    Slot::Unique {
                        name: name.clone(),
                        method0,
                    },
                );
            }
            Some(Slot::Unique { name: prev, .. }) if prev == name => {}
            Some(_) => {
                entries.insert(key, Slot::Ambiguous);
            }
        }
    };
    for (name, item) in table {
        if item.kind != ItemKind::Vtable {
            continue;
        }
        if let Some(vt) = item.jir.body().and_then(Body::as_vtable) {
            if let Some(def) = vt.trait_def().filter(|d| any_principals.contains(d)) {
                let str_ok = !cfg.may_split_fstr_vtables
                    || item
                        .jir
                        .interns()
                        .is_some_and(|ins| !ty_may_carry_str(&ins.types, vt.concrete));
                let method0 = if !name.as_str().ends_with("$fstr")
                    && live_vts.contains(name)
                    && vt.methods.len() == 1
                    && str_ok
                {
                    match &vt.methods[0] {
                        VtableMethod::Method(target) => item
                            .jir
                            .interns()
                            .and_then(|ins| ins.str(target.link_name))
                            .map(|s| JsName::new(s.to_owned())),
                        _ => None,
                    }
                } else {
                    None
                };
                record((vt.concrete, def), name, method0);
            } else if live_vts.contains(name) {
                if let Some(VtableMethod::Method(target)) = vt.methods.first() {
                    if let Some(m0) = item.jir.interns().and_then(|ins| ins.str(target.link_name)) {
                        other_live_vtable_m0
                            .entry(vt.concrete)
                            .or_default()
                            .insert(JsName::new(m0.to_owned()));
                    } else {
                        poisoned_concretes.insert(vt.concrete);
                    }
                }
            }
        } else if let Some(ThinSummaryKind::Vtable(fact)) =
            item.jir.summary().and_then(|s| s.thin()).map(|t| &t.kind)
        {
            if let Some(def) = fact.trait_def().filter(|d| any_principals.contains(d)) {
                // When `fat_region` cannot run (`!may_split_fstr_vtables`), `ThinVtableFact`
                // already carries exact `(concrete, trait_ref, methods)` so a single-method live
                // `Any` vtable stays `Unique(name)` across ThinLTO partitions. When `fat_region`
                // may run, fail closed to `Ambiguous` because `!ty_may_carry_str` cannot be proven
                // without decoded types.
                let method0 = if !cfg.may_split_fstr_vtables
                    && !name.as_str().ends_with("$fstr")
                    && live_vts.contains(name)
                    && fact.methods.len() == 1
                {
                    fact.methods[0].clone()
                } else {
                    None
                };
                record((fact.concrete, def), name, method0);
            } else if live_vts.contains(name) {
                if let Some(Some(m0)) = fact.methods.first() {
                    other_live_vtable_m0
                        .entry(fact.concrete)
                        .or_default()
                        .insert(m0.clone());
                }
            }
        } else {
            // Opaque vtable without decoded body or thin summary: fail closed globally.
            return BTreeMap::new();
        }
    }
    entries
        .into_iter()
        .filter_map(|(k, v)| match v {
            Slot::Unique { name, method0 }
                if !poisoned_concretes.contains(&k.0)
                    && !other_live_vtable_m0
                        .get(&k.0)
                        .is_some_and(|set| set.contains(&method0)) =>
            {
                Some((k, name))
            }
            _ => None,
        })
        .collect()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct DynAnyTypeIdOrigin {
    fat: ValueId,
    principal: DefinitionId,
    call_result: ValueId,
}

struct LocalFacts {
    val_tid: BTreeMap<ValueId, (TypeId, u128)>,
    ref_tid: BTreeMap<ValueId, (TypeId, u128)>,
    val_int: BTreeMap<ValueId, (u128, IntWidth)>,
    val_any_tid: BTreeMap<ValueId, DynAnyTypeIdOrigin>,
    ref_any_tid: BTreeMap<ValueId, DynAnyTypeIdOrigin>,
}

fn func_mentions_foldable(
    func: &Func,
    table: &BTreeMap<JsName, LinkItem>,
    interns: &Interns,
    const_type_id_fns: &BTreeMap<JsName, (TypeId, u128)>,
    const_bool_fns: &BTreeMap<JsName, bool>,
    const_int_fns: &BTreeMap<JsName, (u128, IntWidth)>,
    has_any_vtables: bool,
) -> (bool, bool) {
    let mut mentions_tid = false;
    let mut has_switch = false;
    let mut calls_const_int = false;
    for block in &func.blocks {
        if matches!(block.term, RTerm::Switch { .. }) {
            has_switch = true;
        }
        for op in block.all_ops() {
            match &op.kind {
                OpKind::Const(tree) if const_tree_has_type_id(tree) => {
                    mentions_tid = true;
                }
                OpKind::Intrinsic { name, .. }
                    if matches!(interns.str(*name), Some("type_id" | "type_id_eq")) =>
                {
                    mentions_tid = true;
                }
                OpKind::Call {
                    callee: RCallee::Virtual { slot, .. },
                    ..
                } if has_any_vtables && *slot == ANY_TYPE_ID_VTABLE_SLOT => {
                    mentions_tid = true;
                }
                OpKind::Call {
                    callee: RCallee::Direct { link_name, .. },
                    semantic,
                    args,
                    ..
                } => {
                    if let Some(callee_name) = interns.str(*link_name) {
                        if const_type_id_fns.contains_key(callee_name)
                            || const_bool_fns.contains_key(callee_name)
                            || classify_core_type_id_cmp(semantic, table, callee_name).is_some()
                        {
                            mentions_tid = true;
                        } else if args.is_empty() && const_int_fns.contains_key(callee_name) {
                            calls_const_int = true;
                        }
                    }
                }
                _ => {}
            }
            if mentions_tid {
                return (true, true);
            }
        }
    }
    (false, has_switch && calls_const_int)
}

fn propagate_agreed_block_param<T: Copy + Eq>(
    map: &mut BTreeMap<ValueId, T>,
    edges: &[Vec<ValueId>],
    idx: usize,
    param: ValueId,
) {
    if map.contains_key(&param) {
        return;
    }
    let mut agreed: Option<T> = None;
    for edge in edges {
        let Some(&arg) = edge.get(idx) else {
            return;
        };
        if arg == param {
            continue;
        }
        let Some(&val) = map.get(&arg) else {
            return;
        };
        if let Some(prev) = agreed {
            if prev != val {
                return;
            }
        } else {
            agreed = Some(val);
        }
    }
    if let Some(val) = agreed {
        map.insert(param, val);
    }
}

fn match_dyn_any_type_id_call(
    func: &Func,
    table: &TypeTable,
    any_principals: &BTreeSet<DefinitionId>,
    receiver: TypeId,
    args: &[ValueId],
    result: ValueId,
) -> Option<DynAnyTypeIdOrigin> {
    if args.len() != 1 || any_principals.is_empty() {
        return None;
    }
    let fat = args[0];
    let Some(TypeKind::Dynamic {
        principal: Some(principal),
        ..
    }) = table.get(table.peeled(receiver)).map(|d| &d.kind)
    else {
        return None;
    };
    if !any_principals.contains(&principal.def) {
        return None;
    }
    let fat_ok = func.values.get(fat).is_some_and(|def| {
        def.carrier == Carrier::Baseline
            && table.pointee(table.peeled(def.ty)).is_some_and(|pt| {
                matches!(
                    table.get(table.peeled(pt)).map(|d| &d.kind),
                    Some(TypeKind::Dynamic {
                        principal: Some(p),
                        ..
                    }) if p == principal
                )
            })
    });
    fat_ok.then_some(DynAnyTypeIdOrigin {
        fat,
        principal: principal.def,
        call_result: result,
    })
}

fn collect_local_facts(
    func: &Func,
    interns: &Interns,
    const_type_id_fns: &BTreeMap<JsName, (TypeId, u128)>,
    const_bool_fns: &BTreeMap<JsName, bool>,
    const_int_fns: &BTreeMap<JsName, (u128, IntWidth)>,
    any_principals: &BTreeSet<DefinitionId>,
) -> LocalFacts {
    let table = &interns.types;
    let immut_cells = collect_immutable_single_write_cells(func);
    let mut val_tid: BTreeMap<ValueId, (TypeId, u128)> = BTreeMap::new();
    let mut ref_tid: BTreeMap<ValueId, (TypeId, u128)> = BTreeMap::new();
    let mut val_int: BTreeMap<ValueId, (u128, IntWidth)> = BTreeMap::new();
    let mut cell_tid: BTreeMap<CellId, (TypeId, u128)> = BTreeMap::new();
    let mut cell_int: BTreeMap<CellId, (u128, IntWidth)> = BTreeMap::new();
    let mut val_any_tid: BTreeMap<ValueId, DynAnyTypeIdOrigin> = BTreeMap::new();
    let mut ref_any_tid: BTreeMap<ValueId, DynAnyTypeIdOrigin> = BTreeMap::new();
    let mut cell_any_tid: BTreeMap<CellId, DynAnyTypeIdOrigin> = BTreeMap::new();

    // Collect incoming edges for each block so constant-valued block parameters propagate.
    let mut incoming: BTreeMap<RBlockId, Vec<Vec<ValueId>>> = BTreeMap::new();
    for block in &func.blocks {
        for (target, args) in block.term.edges() {
            incoming.entry(target).or_default().push(args.to_vec());
        }
    }

    for _ in 0..MAX_LOCAL_ROUNDS {
        let before = val_tid.len()
            + ref_tid.len()
            + val_int.len()
            + cell_tid.len()
            + cell_int.len()
            + val_any_tid.len()
            + ref_any_tid.len()
            + cell_any_tid.len();

        // Propagate block parameters whose every incoming edge passes the same constant.
        for (block_id, block) in func.blocks.iter_enumerated() {
            if block.params.is_empty() {
                continue;
            }
            let Some(edges) = incoming.get(&block_id) else {
                continue;
            };
            if edges.is_empty() {
                continue;
            }
            for (idx, &param) in block.params.iter().enumerate() {
                propagate_agreed_block_param(&mut val_int, edges, idx, param);
                propagate_agreed_block_param(&mut val_tid, edges, idx, param);
                propagate_agreed_block_param(&mut val_any_tid, edges, idx, param);
            }
        }

        for block in &func.blocks {
            for op in block.all_ops() {
                if let OpKind::CellStore { cell, v } = &op.kind {
                    if immut_cells.contains(cell) {
                        if let Some(&t) = val_tid.get(v) {
                            cell_tid.insert(*cell, t);
                        }
                        if let Some(&c) = val_int.get(v) {
                            cell_int.insert(*cell, c);
                        }
                        if let Some(&origin) = val_any_tid.get(v) {
                            cell_any_tid.insert(*cell, origin);
                        }
                    }
                    continue;
                }
                let Some(result) = op.result else {
                    continue;
                };
                match &op.kind {
                    OpKind::Const(tree) => {
                        if let ConstTree::Scalar { bits, width } = tree {
                            val_int.insert(result, (*bits, *width));
                        } else if let Some(tid) = extract_const_type_id(tree) {
                            val_tid.insert(result, tid);
                        } else if let Some(tid) = extract_const_type_id_ref(tree) {
                            ref_tid.insert(result, tid);
                        }
                    }
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } => {
                        if let Some(&t) = val_tid.get(src) {
                            val_tid.insert(result, t);
                        }
                        if let Some(&t) = ref_tid.get(src) {
                            ref_tid.insert(result, t);
                        }
                        if let Some(&c) = val_int.get(src) {
                            val_int.insert(result, c);
                        }
                        if let Some(&origin) = val_any_tid.get(src) {
                            val_any_tid.insert(result, origin);
                        }
                        if let Some(&origin) = ref_any_tid.get(src) {
                            ref_any_tid.insert(result, origin);
                        }
                    }
                    OpKind::CellLoad(cell) => {
                        if let Some(&t) = cell_tid.get(cell) {
                            val_tid.insert(result, t);
                        }
                        if let Some(&c) = cell_int.get(cell) {
                            val_int.insert(result, c);
                        }
                        if let Some(&origin) = cell_any_tid.get(cell) {
                            val_any_tid.insert(result, origin);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path,
                        mutable: false,
                    } if path.is_empty() => {
                        if let Some(&t) = cell_tid.get(cell) {
                            ref_tid.insert(result, t);
                        }
                        if let Some(&origin) = cell_any_tid.get(cell) {
                            ref_any_tid.insert(result, origin);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    } if path.is_empty() => {
                        if let Some(&t) = val_tid.get(src) {
                            ref_tid.insert(result, t);
                        }
                        if let Some(&origin) = val_any_tid.get(src) {
                            ref_any_tid.insert(result, origin);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    } if path.as_slice() == [mires_jir_ssa::repr::Proj::Deref] => {
                        if let Some(&t) = ref_tid.get(src) {
                            ref_tid.insert(result, t);
                        }
                        if let Some(&origin) = ref_any_tid.get(src) {
                            ref_any_tid.insert(result, origin);
                        }
                    }
                    OpKind::Deref(ptr) => {
                        if let Some(&t) = ref_tid.get(ptr) {
                            val_tid.insert(result, t);
                        }
                        if let Some(&origin) = ref_any_tid.get(ptr) {
                            val_any_tid.insert(result, origin);
                        }
                    }
                    OpKind::Intrinsic {
                        name, types, args, ..
                    } => match interns.str(*name) {
                        Some("type_id") => {
                            if let Some(&ty) = types.first() {
                                val_tid.insert(result, (ty, ty.0));
                            }
                        }
                        Some("type_id_eq") if args.len() == 2 => {
                            if let (Some(&(_, a)), Some(&(_, b))) =
                                (val_tid.get(&args[0]), val_tid.get(&args[1]))
                            {
                                val_int.insert(result, (u128::from(a == b), IntWidth::W8));
                            }
                        }
                        _ => {}
                    },
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v,
                        to,
                        ..
                    } => {
                        if let Some(&(_, bits)) = val_tid.get(v) {
                            if table.int_info(*to).is_some_and(|(_, b)| b == 128) {
                                val_int.insert(result, (bits, IntWidth::W128));
                            }
                        }
                    }
                    OpKind::Unary {
                        op: UnaryOp::Not,
                        v,
                        ty,
                    } => {
                        if matches!(table.get(*ty).map(|d| &d.kind), Some(TypeKind::Bool)) {
                            if let Some(&(bits, _)) = val_int.get(v) {
                                val_int.insert(result, (u128::from(bits == 0), IntWidth::W8));
                            }
                        }
                    }
                    OpKind::Binary { op: bin, l, r, ty } => {
                        if let Some(folded) = eval_const_binary(table, *bin, *ty, &val_int, *l, *r)
                        {
                            val_int.insert(result, folded);
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Virtual { slot, receiver },
                        args,
                        ..
                    } if *slot == ANY_TYPE_ID_VTABLE_SLOT => {
                        if let Some(origin) = match_dyn_any_type_id_call(
                            func,
                            table,
                            any_principals,
                            *receiver,
                            args,
                            result,
                        ) {
                            val_any_tid.insert(result, origin);
                        }
                    }
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        args,
                        ..
                    } => {
                        if let Some(callee_name) = interns.str(*link_name) {
                            if args.is_empty() {
                                if let Some(&t) = const_type_id_fns.get(callee_name) {
                                    val_tid.insert(result, t);
                                } else if let Some(&b) = const_bool_fns.get(callee_name) {
                                    val_int.insert(result, (u128::from(b), IntWidth::W8));
                                } else if let Some(&c) = const_int_fns.get(callee_name) {
                                    val_int.insert(result, c);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let after = val_tid.len()
            + ref_tid.len()
            + val_int.len()
            + cell_tid.len()
            + cell_int.len()
            + val_any_tid.len()
            + ref_any_tid.len()
            + cell_any_tid.len();
        if after == before {
            break;
        }
    }

    LocalFacts {
        val_tid,
        ref_tid,
        val_int,
        val_any_tid,
        ref_any_tid,
    }
}

fn eval_const_binary(
    table: &TypeTable,
    op: BinaryOp,
    ty: TypeId,
    val_int: &BTreeMap<ValueId, (u128, IntWidth)>,
    l: ValueId,
    r: ValueId,
) -> Option<(u128, IntWidth)> {
    let (&(lb, lwidth), &(rb, rwidth)) = (val_int.get(&l)?, val_int.get(&r)?);
    let is_bool = matches!(table.get(ty).map(|d| &d.kind), Some(TypeKind::Bool));
    let int_info = table.int_info(ty);
    if !is_bool && int_info.is_none() {
        return None;
    }
    let is_unsigned = int_info.is_some_and(|(signed, _)| !signed);
    let lv = lwidth.truncate(lb);
    let rv = rwidth.truncate(rb);
    match op {
        BinaryOp::Eq => Some((u128::from(lv == rv), IntWidth::W8)),
        BinaryOp::Ne => Some((u128::from(lv != rv), IntWidth::W8)),
        BinaryOp::Lt if is_unsigned => Some((u128::from(lv < rv), IntWidth::W8)),
        BinaryOp::Le if is_unsigned => Some((u128::from(lv <= rv), IntWidth::W8)),
        BinaryOp::Gt if is_unsigned => Some((u128::from(lv > rv), IntWidth::W8)),
        BinaryOp::Ge if is_unsigned => Some((u128::from(lv >= rv), IntWidth::W8)),
        BinaryOp::BitAnd if is_bool => Some((u128::from((lv != 0) && (rv != 0)), IntWidth::W8)),
        BinaryOp::BitOr if is_bool => Some((u128::from((lv != 0) || (rv != 0)), IntWidth::W8)),
        _ => None,
    }
}

/// Checks whether an op is strictly effect-free (cannot panic, throw, mutate external memory, or
/// invoke an arbitrary callee) so a 0-arg function containing only such ops can be safely
/// summarized to a compile-time `TypeId`, `bool`, or scalar integer.
fn is_pure_summary_op(
    op: &Op,
    interns: &Interns,
    const_type_id_fns: &BTreeMap<JsName, (TypeId, u128)>,
    const_bool_fns: &BTreeMap<JsName, bool>,
    const_int_fns: &BTreeMap<JsName, (u128, IntWidth)>,
) -> bool {
    match &op.kind {
        OpKind::Const(_)
        | OpKind::Copy(_)
        | OpKind::Move(_)
        | OpKind::Aggregate { .. }
        | OpKind::Repeat { .. }
        | OpKind::Field { .. }
        | OpKind::Discriminant(_)
        | OpKind::CellAlloc(_)
        | OpKind::CellLoad(_)
        | OpKind::CellStore { .. }
        | OpKind::BorrowView { mutable: false, .. }
        | OpKind::Deref(_)
        | OpKind::Binary { .. }
        | OpKind::Unary { .. }
        | OpKind::Cast { .. } => true,
        OpKind::Drop { glue, .. } => matches!(glue, mires_object::jir::semantic::DropGlue::None),
        OpKind::Intrinsic { name, .. } => {
            matches!(interns.str(*name), Some("type_id" | "type_id_eq"))
        }
        OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            args,
            ..
        } if args.is_empty() => interns.str(*link_name).is_some_and(|callee| {
            const_type_id_fns.contains_key(callee)
                || const_bool_fns.contains_key(callee)
                || const_int_fns.contains_key(callee)
        }),
        _ => false,
    }
}

/// Summarizes a strictly pure 0-arg function whose entry block reaches a `Return(Some(v))` along
/// an acyclic chain of unconditional `Goto`s to a constant `TypeId`, `bool`, or scalar integer.
fn summarize_pure_zero_arg(
    func: &Func,
    interns: &Interns,
    const_type_id_fns: &BTreeMap<JsName, (TypeId, u128)>,
    const_bool_fns: &BTreeMap<JsName, bool>,
    const_int_fns: &BTreeMap<JsName, (u128, IntWidth)>,
) -> Option<PureSummary> {
    if !func.params().is_empty() || func.blocks.is_empty() {
        return None;
    }
    let table = &interns.types;
    let mut visited = BTreeSet::new();
    let mut cur = RBlockId(0);
    let ret_val = loop {
        if !visited.insert(cur) {
            return None;
        }
        let block = func.blocks.get(cur)?;
        for op in &block.plain_ops {
            if !is_pure_summary_op(
                op,
                interns,
                const_type_id_fns,
                const_bool_fns,
                const_int_fns,
            ) {
                return None;
            }
        }
        match &block.term {
            RTerm::Goto(target) => cur = target.block,
            RTerm::Return(Some(v)) => break *v,
            _ => return None,
        }
    };
    let empty_principals = BTreeSet::new();
    let facts = collect_local_facts(
        func,
        interns,
        const_type_id_fns,
        const_bool_fns,
        const_int_fns,
        &empty_principals,
    );
    if let Some(&tid) = facts.val_tid.get(&ret_val) {
        return Some(PureSummary::TypeId(tid));
    }
    if matches!(
        table.get(func.sig.result).map(|d| &d.kind),
        Some(TypeKind::Bool)
    ) {
        if let Some(&(bits, _)) = facts.val_int.get(&ret_val) {
            return Some(PureSummary::Bool(bits != 0));
        }
    }
    if table.int_info(func.sig.result).is_some() {
        if let Some(&(bits, width)) = facts.val_int.get(&ret_val) {
            return Some(PureSummary::Int(bits, width));
        }
    }
    None
}

enum PureSummary {
    TypeId((TypeId, u128)),
    Bool(bool),
    Int(u128, IntWidth),
}

/// Evaluates whether a single op can be folded to a `ConstTree::Scalar` using `facts` and pure
/// summaries.
fn try_fold_op(
    op: &Op,
    table: &BTreeMap<JsName, LinkItem>,
    interns: &Interns,
    facts: &LocalFacts,
    const_bool_fns: &BTreeMap<JsName, bool>,
) -> Option<ConstTree> {
    let _ = op.result?;
    let ty_table = &interns.types;
    match &op.kind {
        OpKind::Call {
            callee: RCallee::Direct { link_name, .. },
            semantic,
            args,
            ..
        } => {
            let callee_name = interns.str(*link_name)?;
            if args.is_empty() {
                if let Some(&b) = const_bool_fns.get(callee_name) {
                    return Some(ConstTree::Scalar {
                        bits: u128::from(b),
                        width: IntWidth::W8,
                    });
                }
            }
            if args.len() == 2 {
                match classify_core_type_id_cmp(semantic, table, callee_name)? {
                    CoreTypeIdCmp::ValEq => {
                        let (_, a) = *facts.val_tid.get(&args[0])?;
                        let (_, b) = *facts.val_tid.get(&args[1])?;
                        return Some(ConstTree::Scalar {
                            bits: u128::from(a == b),
                            width: IntWidth::W8,
                        });
                    }
                    CoreTypeIdCmp::RefEq => {
                        let (_, a) = *facts.ref_tid.get(&args[0])?;
                        let (_, b) = *facts.ref_tid.get(&args[1])?;
                        return Some(ConstTree::Scalar {
                            bits: u128::from(a == b),
                            width: IntWidth::W8,
                        });
                    }
                    CoreTypeIdCmp::RefNe => {
                        let (_, a) = *facts.ref_tid.get(&args[0])?;
                        let (_, b) = *facts.ref_tid.get(&args[1])?;
                        return Some(ConstTree::Scalar {
                            bits: u128::from(a != b),
                            width: IntWidth::W8,
                        });
                    }
                }
            }
            None
        }
        OpKind::Intrinsic { name, args, .. } => {
            if interns.str(*name) == Some("type_id_eq") && args.len() == 2 {
                let (_, a) = *facts.val_tid.get(&args[0])?;
                let (_, b) = *facts.val_tid.get(&args[1])?;
                return Some(ConstTree::Scalar {
                    bits: u128::from(a == b),
                    width: IntWidth::W8,
                });
            }
            None
        }
        OpKind::Cast {
            kind: CastKind::Transmute,
            v,
            to,
            ..
        } => {
            let (_, bits) = *facts.val_tid.get(v)?;
            if ty_table.int_info(*to).is_some_and(|(_, b)| b == 128) {
                return Some(ConstTree::Scalar {
                    bits,
                    width: IntWidth::W128,
                });
            }
            None
        }
        OpKind::Unary {
            op: UnaryOp::Not,
            v,
            ty,
        } => {
            if matches!(ty_table.get(*ty).map(|d| &d.kind), Some(TypeKind::Bool)) {
                let (bits, _) = *facts.val_int.get(v)?;
                return Some(ConstTree::Scalar {
                    bits: u128::from(bits == 0),
                    width: IntWidth::W8,
                });
            }
            None
        }
        OpKind::Binary { op: bin, l, r, ty } => {
            let (bits, width) = eval_const_binary(ty_table, *bin, *ty, &facts.val_int, *l, *r)?;
            Some(ConstTree::Scalar { bits, width })
        }
        _ => None,
    }
}

struct VtableEqFold {
    fat: ValueId,
    vtable: mires_object::jir::interns::StrId,
    negated: bool,
    call_result: ValueId,
}

fn collect_def_locs(func: &Func) -> BTreeMap<ValueId, (RBlockId, Option<usize>)> {
    let mut locs = BTreeMap::new();
    for (blk_id, block) in func.blocks.iter_enumerated() {
        for &param in &block.params {
            locs.insert(param, (blk_id, None));
        }
        for (idx, op) in block.plain_ops.iter().enumerate() {
            if let Some(res) = op.result {
                locs.insert(res, (blk_id, Some(idx)));
            }
        }
        if let RTerm::Invoke { op, .. } = &block.term {
            if let Some(res) = op.result {
                locs.insert(res, (blk_id, Some(block.plain_ops.len())));
            }
        }
    }
    locs
}

fn value_dominates_op(
    doms: &Dominators,
    def_locs: &BTreeMap<ValueId, (RBlockId, Option<usize>)>,
    val: ValueId,
    use_block: RBlockId,
    use_op_idx: usize,
) -> bool {
    let Some(&(def_block, def_op_idx)) = def_locs.get(&val) else {
        return false;
    };
    if def_block == use_block {
        def_op_idx.is_none_or(|idx| idx < use_op_idx)
    } else {
        doms.dominates(def_block, use_block)
    }
}

/// Checks whether a `TypeId` comparison op compares `<dyn core::any::Any>::type_id(fat)` against a
/// compile-time constant `TypeId::of::<T>()` whose unique `dyn core::any::Any` vtable is resolved
/// (or lazily interned when `interns` allows copy-on-write mutation), allowing an exact rewrite to
/// `OpKind::VtableEq { fat, vtable }` (or its boolean negation for `PartialEq::ne`).
#[expect(
    clippy::too_many_arguments,
    reason = "reads pass maps, dominance tables, and op location to validate VtableEq rewrite"
)]
fn try_fold_op_to_vtable_eq(
    func: &Func,
    op: &Op,
    blk_id: RBlockId,
    op_idx: usize,
    table: &BTreeMap<JsName, LinkItem>,
    interns: &mut CowInterns<'_>,
    facts: &LocalFacts,
    any_vtables: &BTreeMap<(TypeId, DefinitionId), JsName>,
    doms: &Dominators,
    def_locs: &BTreeMap<ValueId, (RBlockId, Option<usize>)>,
) -> Option<VtableEqFold> {
    if any_vtables.is_empty() {
        return None;
    }
    let res = op.result?;
    let res_def = func.values.get(res)?;
    if res_def.carrier != Carrier::Baseline {
        return None;
    }
    let ins_ref = interns.as_ref();
    let ty_table = &ins_ref.types;
    if !matches!(
        ty_table.get(ty_table.peeled(res_def.ty)).map(|d| &d.kind),
        Some(TypeKind::Bool)
    ) {
        return None;
    }

    let (origin, const_ty, negated) =
        match &op.kind {
            OpKind::Intrinsic { name, args, .. }
                if ins_ref.str(*name) == Some("type_id_eq") && args.len() == 2 =>
            {
                match (
                    facts.val_any_tid.get(&args[0]),
                    facts.val_tid.get(&args[1]),
                    facts.val_tid.get(&args[0]),
                    facts.val_any_tid.get(&args[1]),
                ) {
                    (Some(&orig), Some(&(ty, _)), _, _) | (_, _, Some(&(ty, _)), Some(&orig)) => {
                        (orig, ty, false)
                    }
                    _ => return None,
                }
            }
            OpKind::Call {
                callee: RCallee::Direct { link_name, .. },
                semantic,
                args,
                ..
            } if args.len() == 2 => {
                let callee_name = ins_ref.str(*link_name)?;
                match classify_core_type_id_cmp(semantic, table, callee_name)? {
                    CoreTypeIdCmp::ValEq => match (
                        facts.val_any_tid.get(&args[0]),
                        facts.val_tid.get(&args[1]),
                        facts.val_tid.get(&args[0]),
                        facts.val_any_tid.get(&args[1]),
                    ) {
                        (Some(&orig), Some(&(ty, _)), _, _)
                        | (_, _, Some(&(ty, _)), Some(&orig)) => (orig, ty, false),
                        _ => return None,
                    },
                    CoreTypeIdCmp::RefEq => match (
                        facts.ref_any_tid.get(&args[0]),
                        facts.ref_tid.get(&args[1]),
                        facts.ref_tid.get(&args[0]),
                        facts.ref_any_tid.get(&args[1]),
                    ) {
                        (Some(&orig), Some(&(ty, _)), _, _)
                        | (_, _, Some(&(ty, _)), Some(&orig)) => (orig, ty, false),
                        _ => return None,
                    },
                    CoreTypeIdCmp::RefNe => match (
                        facts.ref_any_tid.get(&args[0]),
                        facts.ref_tid.get(&args[1]),
                        facts.ref_tid.get(&args[0]),
                        facts.ref_any_tid.get(&args[1]),
                    ) {
                        (Some(&orig), Some(&(ty, _)), _, _)
                        | (_, _, Some(&(ty, _)), Some(&orig)) => (orig, ty, true),
                        _ => return None,
                    },
                }
            }
            _ => return None,
        };

    let vt_name = any_vtables.get(&(const_ty, origin.principal))?;
    if !value_dominates_op(doms, def_locs, origin.fat, blk_id, op_idx) {
        return None;
    }
    let vt_sym = interns.resolve_or_intern_str(vt_name.as_str())?;
    Some(VtableEqFold {
        fat: origin.fat,
        vtable: vt_sym,
        negated,
        call_result: origin.call_result,
    })
}

/// Removes `<dyn core::any::Any>::type_id` virtual calls (and their single-write local cell /
/// pure alias chain) once every comparison consuming their result has been rewritten to
/// `OpKind::VtableEq` and zero other uses remain.
fn cleanup_dead_any_type_id_calls(func: &mut Func, replaced_calls: &BTreeSet<ValueId>) -> bool {
    if replaced_calls.is_empty() {
        return false;
    }
    let immut_cells = collect_immutable_single_write_cells(func);
    let mut chain_vals = replaced_calls.clone();
    let mut chain_cells: BTreeSet<CellId> = BTreeSet::new();
    let mut safe_borrow_ptrs: BTreeSet<ValueId> = BTreeSet::new();
    for _ in 0..MAX_LOCAL_ROUNDS {
        let before = chain_vals.len() + chain_cells.len() + safe_borrow_ptrs.len();
        for block in &func.blocks {
            for op in block.all_ops() {
                match &op.kind {
                    OpKind::CellStore { cell, v }
                        if immut_cells.contains(cell) && chain_vals.contains(v) =>
                    {
                        chain_cells.insert(*cell);
                    }
                    OpKind::Copy(src)
                    | OpKind::Move(src)
                    | OpKind::Cast {
                        kind: CastKind::Subtype,
                        v: src,
                        ..
                    } if chain_vals.contains(src) => {
                        if let Some(res) = op.result {
                            chain_vals.insert(res);
                        }
                    }
                    OpKind::CellLoad(cell) if chain_cells.contains(cell) => {
                        if let Some(res) = op.result {
                            chain_vals.insert(res);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path,
                        mutable: false,
                    } if path.is_empty() && chain_cells.contains(cell) => {
                        if let Some(res) = op.result {
                            chain_vals.insert(res);
                            safe_borrow_ptrs.insert(res);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    } if path.is_empty() && chain_vals.contains(src) => {
                        if let Some(res) = op.result {
                            chain_vals.insert(res);
                            safe_borrow_ptrs.insert(res);
                        }
                    }
                    OpKind::BorrowView {
                        root: Root::Value(src),
                        path,
                        mutable: false,
                    } if path.as_slice() == [mires_jir_ssa::repr::Proj::Deref]
                        && safe_borrow_ptrs.contains(src) =>
                    {
                        if let Some(res) = op.result {
                            chain_vals.insert(res);
                            safe_borrow_ptrs.insert(res);
                        }
                    }
                    OpKind::Deref(ptr) if safe_borrow_ptrs.contains(ptr) => {
                        if let Some(res) = op.result {
                            chain_vals.insert(res);
                        }
                    }
                    _ => {}
                }
            }
        }
        if chain_vals.len() + chain_cells.len() + safe_borrow_ptrs.len() == before {
            break;
        }
    }

    let mut any_removed = false;
    for _ in 0..MAX_LOCAL_ROUNDS {
        let mut val_uses = vec![0u32; func.values.len()];
        let mut cell_reads: BTreeSet<CellId> = BTreeSet::new();
        for block in &func.blocks {
            for op in block.all_ops() {
                op.kind.for_each_use(|v| {
                    if let Some(slot) = val_uses.get_mut(v.0 as usize) {
                        *slot = slot.saturating_add(1);
                    }
                });
                match &op.kind {
                    OpKind::CellLoad(c)
                    | OpKind::BorrowView {
                        root: Root::Cell(c),
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Cell(c),
                        ..
                    } => {
                        cell_reads.insert(*c);
                    }
                    OpKind::Drop {
                        root: Root::Cell(c),
                        glue,
                        ..
                    } if !matches!(glue, DropGlue::None) => {
                        cell_reads.insert(*c);
                    }
                    _ => {}
                }
            }
            block.term.for_each_use(|v| {
                if let Some(slot) = val_uses.get_mut(v.0 as usize) {
                    *slot = slot.saturating_add(1);
                }
            });
        }

        let mut round_removed = false;
        for block in &mut func.blocks {
            let before_len = block.plain_ops.len();
            block.plain_ops.retain(|op| {
                if let OpKind::CellStore { cell, v } = &op.kind {
                    if chain_cells.contains(cell)
                        && chain_vals.contains(v)
                        && !cell_reads.contains(cell)
                    {
                        return false;
                    }
                    return true;
                }
                let Some(res) = op.result else {
                    return true;
                };
                if val_uses.get(res.0 as usize).copied().unwrap_or(1) != 0 {
                    return true;
                }
                if replaced_calls.contains(&res) {
                    return false;
                }
                if !chain_vals.contains(&res) {
                    return true;
                }
                !matches!(
                    &op.kind,
                    OpKind::Copy(_)
                        | OpKind::Move(_)
                        | OpKind::Cast {
                            kind: CastKind::Subtype,
                            ..
                        }
                        | OpKind::CellLoad(_)
                        | OpKind::BorrowView { mutable: false, .. }
                        | OpKind::Deref(_)
                )
            });
            if block.plain_ops.len() != before_len {
                round_removed = true;
            }
            let drop_invoke = matches!(
                &block.term,
                RTerm::Invoke { op, .. }
                    if op.result.is_some_and(|res| {
                        replaced_calls.contains(&res)
                            && val_uses.get(res.0 as usize).copied().unwrap_or(1) == 0
                    })
            );
            if drop_invoke {
                let term = std::mem::replace(&mut block.term, RTerm::Unreachable);
                if let RTerm::Invoke { normal, .. } = term {
                    block.term = RTerm::Goto(normal);
                    round_removed = true;
                }
            }
        }

        if round_removed {
            any_removed = true;
        } else {
            break;
        }
    }
    any_removed
}

#[expect(
    clippy::too_many_arguments,
    reason = "per-function TypeId folding worker receiving whole-program summary tables and CoW interns"
)]
fn fold_function(
    func: &mut Func,
    table: &BTreeMap<JsName, LinkItem>,
    interns: &mut CowInterns<'_>,
    const_type_id_fns: &BTreeMap<JsName, (TypeId, u128)>,
    const_bool_fns: &BTreeMap<JsName, bool>,
    const_int_fns: &BTreeMap<JsName, (u128, IntWidth)>,
    any_principals: &BTreeSet<DefinitionId>,
    any_vtables: &BTreeMap<(TypeId, DefinitionId), JsName>,
    mentions_tid: bool,
) -> (bool, usize) {
    let mut any_changed = false;
    let mut pruned_cfg = false;
    let mut vtable_eq_folds = 0usize;
    for _ in 0..4 {
        let facts = collect_local_facts(
            func,
            interns.as_ref(),
            const_type_id_fns,
            const_bool_fns,
            const_int_fns,
            any_principals,
        );
        let doms = (!any_vtables.is_empty()
            && (!facts.val_any_tid.is_empty() || !facts.ref_any_tid.is_empty()))
        .then(|| Dominators::of(func));
        let def_locs = doms.as_ref().map(|_| collect_def_locs(func));
        let mut replaced_any_calls: BTreeSet<ValueId> = BTreeSet::new();
        let mut round_changed = false;

        let n_blocks = func.blocks.len();
        for blk_idx in 0..n_blocks {
            let blk_id = RBlockId(blk_idx as u32);
            let mut plain_vtable_rewrites: Vec<(usize, VtableEqFold)> = Vec::new();
            for op_idx in 0..func.blocks[blk_id].plain_ops.len() {
                if let Some(const_tree) = try_fold_op(
                    &func.blocks[blk_id].plain_ops[op_idx],
                    table,
                    interns.as_ref(),
                    &facts,
                    const_bool_fns,
                ) {
                    func.blocks[blk_id].plain_ops[op_idx].kind = OpKind::Const(const_tree);
                    round_changed = true;
                } else if let (Some(doms), Some(def_locs)) = (&doms, &def_locs) {
                    if let Some(fold) = try_fold_op_to_vtable_eq(
                        func,
                        &func.blocks[blk_id].plain_ops[op_idx],
                        blk_id,
                        op_idx,
                        table,
                        interns,
                        &facts,
                        any_vtables,
                        doms,
                        def_locs,
                    ) {
                        plain_vtable_rewrites.push((op_idx, fold));
                    }
                }
            }
            for (op_idx, fold) in plain_vtable_rewrites.into_iter().rev() {
                let origin = func.blocks[blk_id].plain_ops[op_idx].origin;
                if fold.negated {
                    let res = func.blocks[blk_id].plain_ops[op_idx]
                        .result
                        .expect("VtableEqFold requires result");
                    let bool_ty = func.values[res].ty;
                    let eq_val = func.push_value(bool_ty, Carrier::Baseline, origin);
                    func.blocks[blk_id].plain_ops[op_idx].kind = OpKind::Unary {
                        op: UnaryOp::Not,
                        v: eq_val,
                        ty: bool_ty,
                    };
                    func.blocks[blk_id].plain_ops.insert(
                        op_idx,
                        Op::value(
                            eq_val,
                            origin,
                            OpKind::VtableEq {
                                fat: fold.fat,
                                vtable: fold.vtable,
                            },
                        ),
                    );
                } else {
                    func.blocks[blk_id].plain_ops[op_idx].kind = OpKind::VtableEq {
                        fat: fold.fat,
                        vtable: fold.vtable,
                    };
                }
                replaced_any_calls.insert(fold.call_result);
                vtable_eq_folds += 1;
                round_changed = true;
            }

            enum InvokeAction {
                FoldConst(ConstTree),
                FoldVtableEq(VtableEqFold),
                PromotePure,
            }
            let invoke_idx = func.blocks[blk_id].plain_ops.len();
            let invoke_action = if let RTerm::Invoke { op, .. } = &func.blocks[blk_id].term {
                if let Some(const_tree) =
                    try_fold_op(op, table, interns.as_ref(), &facts, const_bool_fns)
                {
                    Some(InvokeAction::FoldConst(const_tree))
                } else if let (Some(doms), Some(def_locs)) = (&doms, &def_locs) {
                    if let Some(fold) = try_fold_op_to_vtable_eq(
                        func,
                        op,
                        blk_id,
                        invoke_idx,
                        table,
                        interns,
                        &facts,
                        any_vtables,
                        doms,
                        def_locs,
                    ) {
                        Some(InvokeAction::FoldVtableEq(fold))
                    } else if is_pure_summary_op(
                        op,
                        interns.as_ref(),
                        const_type_id_fns,
                        const_bool_fns,
                        const_int_fns,
                    ) {
                        Some(InvokeAction::PromotePure)
                    } else {
                        None
                    }
                } else if is_pure_summary_op(
                    op,
                    interns.as_ref(),
                    const_type_id_fns,
                    const_bool_fns,
                    const_int_fns,
                ) {
                    Some(InvokeAction::PromotePure)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(action) = invoke_action {
                let term = std::mem::replace(&mut func.blocks[blk_id].term, RTerm::Unreachable);
                if let RTerm::Invoke { op, normal, .. } = term {
                    let mut op = op.into_op();
                    match action {
                        InvokeAction::FoldConst(const_tree) => {
                            op.kind = OpKind::Const(const_tree);
                            func.blocks[blk_id].plain_ops.push(op);
                        }
                        InvokeAction::FoldVtableEq(fold) => {
                            if fold.negated {
                                let res = op.result.expect("VtableEqFold requires result");
                                let bool_ty = func.values[res].ty;
                                let eq_val = func.push_value(bool_ty, Carrier::Baseline, op.origin);
                                func.blocks[blk_id].plain_ops.push(Op::value(
                                    eq_val,
                                    op.origin,
                                    OpKind::VtableEq {
                                        fat: fold.fat,
                                        vtable: fold.vtable,
                                    },
                                ));
                                op.kind = OpKind::Unary {
                                    op: UnaryOp::Not,
                                    v: eq_val,
                                    ty: bool_ty,
                                };
                            } else {
                                op.kind = OpKind::VtableEq {
                                    fat: fold.fat,
                                    vtable: fold.vtable,
                                };
                            }
                            func.blocks[blk_id].plain_ops.push(op);
                            replaced_any_calls.insert(fold.call_result);
                            vtable_eq_folds += 1;
                        }
                        InvokeAction::PromotePure => {
                            func.blocks[blk_id].plain_ops.push(op);
                        }
                    }
                    func.blocks[blk_id].term = RTerm::Goto(normal);
                    round_changed = true;
                }
            }
        }
        if !replaced_any_calls.is_empty() {
            round_changed |= cleanup_dead_any_type_id_calls(func, &replaced_any_calls);
        }
        if round_changed {
            pruned_cfg |= dce::prune_constant_cfg(func, &interns.as_ref().types);
            any_changed = true;
        } else {
            break;
        }
    }
    let changed = if mentions_tid {
        any_changed
    } else {
        pruned_cfg
    };
    (changed, vtable_eq_folds)
}

/// Always-on Stage A pass folding compile-time `TypeId::of` and pure 0-arg scalar metadata
/// (`size_of`, `align_of`, etc.) comparisons and pruning dead branches.
pub(crate) fn fold_const_type_id_branches<S: FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, crate::jir::decline::Decline>>,
) {
    let _ = fold_const_type_id_branches_tracking(table, live, funcs, false);
}

/// Same as [`fold_const_type_id_branches`], returning the exact set of functions modified so
/// incremental caches can track mutations precisely. When `force_run` is `true`, skips the
/// `program_uses_type_id` early-exit gate (used when dirty-closure Phase O runs on a subset of a
/// partition already known to mention `TypeId`).
pub(crate) fn fold_const_type_id_branches_tracking<S: FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, crate::jir::decline::Decline>>,
    force_run: bool,
) -> BTreeSet<JsName> {
    fold_const_type_id_branches_impl(
        table,
        live,
        None,
        funcs,
        AnyVtableFoldConfig::default(),
        force_run,
    )
}

/// ThinLTO / mutable-interns entry point for [`fold_const_type_id_branches`], supporting
/// cross-partition `ThinSummaryKind::Vtable` resolution, `!may_split_fstr_vtables` string-carrying
/// `dyn Any` vtables, and transactional copy-on-write interning of cross-CGU vtable symbols.
///
/// Returns the set of functions modified in `funcs`.
pub(crate) fn fold_const_type_id_branches_with_interns<S: FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    part_interns: &mut BTreeMap<JsName, Arc<Interns>>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, crate::jir::decline::Decline>>,
    cfg: AnyVtableFoldConfig<'_>,
) -> BTreeSet<JsName> {
    fold_const_type_id_branches_impl(table, live, Some(part_interns), funcs, cfg, false)
}

fn fold_const_type_id_branches_impl<S: FuncStage>(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    mut part_interns: Option<&mut BTreeMap<JsName, Arc<Interns>>>,
    funcs: &mut BTreeMap<JsName, Result<VerifiedFunc<S>, crate::jir::decline::Decline>>,
    cfg: AnyVtableFoldConfig<'_>,
    force_run: bool,
) -> BTreeSet<JsName> {
    if !force_run && !program_uses_type_id(table, live, funcs, part_interns.as_deref()) {
        return BTreeSet::new();
    }
    let debug = crate::env::knob_enabled(crate::env::EnvKnob::TypeIdDebug);
    let mut any_principals =
        authenticate_core_any_principals(table, cfg.items, part_interns.as_deref());
    let upcast_disq = collect_upcast_disqualified_any_principals(
        table,
        live,
        funcs,
        part_interns.as_deref(),
        &any_principals,
    );
    any_principals.retain(|p| !upcast_disq.contains(p));
    let any_vtables = collect_unique_any_vtables(table, live, &any_principals, cfg);
    if debug {
        eprintln!(
            "[type_id_fold] any_principals={} any_vtables={} may_split_fstr={} mut_interns={}",
            any_principals.len(),
            any_vtables.len(),
            cfg.may_split_fstr_vtables,
            part_interns.is_some(),
        );
    }
    let mut const_type_id_fns: BTreeMap<JsName, (TypeId, u128)> = BTreeMap::new();
    let mut const_bool_fns: BTreeMap<JsName, bool> = BTreeMap::new();
    let mut const_int_fns: BTreeMap<JsName, (u128, IntWidth)> = BTreeMap::new();
    let mut touched_fns: BTreeSet<JsName> = BTreeSet::new();

    for round in 0..MAX_WHOLE_PROGRAM_ROUNDS {
        let prev_summaries = const_type_id_fns.len() + const_bool_fns.len() + const_int_fns.len();
        for name in live {
            if const_type_id_fns.contains_key(name)
                || const_bool_fns.contains_key(name)
                || const_int_fns.contains_key(name)
            {
                continue;
            }
            let Some(Ok(func)) = funcs.get(name) else {
                continue;
            };
            if !func.params().is_empty() {
                continue;
            }
            let Some(interns) = resolve_func_interns(name, table, part_interns.as_deref()) else {
                continue;
            };
            let allow_bool = touched_fns.contains(name)
                || func_mentions_type_id(func, table, interns, &const_type_id_fns, &const_bool_fns);
            if let Some(summary) = summarize_pure_zero_arg(
                func,
                interns,
                &const_type_id_fns,
                &const_bool_fns,
                &const_int_fns,
            ) {
                match summary {
                    PureSummary::TypeId(tid) => {
                        if debug {
                            let path = table.get(name).map_or("", |it| it.debug_path.as_str());
                            eprintln!("[type_id_fold] r{round} TypeId fn {path} => {:032x}", tid.1);
                        }
                        const_type_id_fns.insert(name.clone(), tid);
                    }
                    PureSummary::Bool(b) if allow_bool => {
                        if debug {
                            let path = table.get(name).map_or("", |it| it.debug_path.as_str());
                            eprintln!("[type_id_fold] r{round} Bool fn {path} => {b}");
                        }
                        const_bool_fns.insert(name.clone(), b);
                    }
                    PureSummary::Bool(_) => {}
                    PureSummary::Int(bits, width) => {
                        if debug {
                            let path = table.get(name).map_or("", |it| it.debug_path.as_str());
                            eprintln!(
                                "[type_id_fold] r{round} Int fn {path} => {bits} ({}B)",
                                width.bytes()
                            );
                        }
                        const_int_fns.insert(name.clone(), (bits, width));
                    }
                }
            }
        }

        let mut any_fn_changed = false;
        let allow_intern_mutation = part_interns.is_some();
        for name in live {
            let Some(cur) = funcs.get(name).and_then(|r| r.as_ref().ok()) else {
                continue;
            };
            let Some(interns) = resolve_func_interns(name, table, part_interns.as_deref()) else {
                continue;
            };
            let (mentions_tid, foldable) = func_mentions_foldable(
                cur,
                table,
                interns,
                &const_type_id_fns,
                &const_bool_fns,
                &const_int_fns,
                !any_vtables.is_empty(),
            );
            if !foldable {
                continue;
            }
            let mut candidate = cur.as_func().clone();
            let mut cow_interns = CowInterns::new(interns, allow_intern_mutation);
            let (changed, vtable_eq_folds) = fold_function(
                &mut candidate,
                table,
                &mut cow_interns,
                &const_type_id_fns,
                &const_bool_fns,
                &const_int_fns,
                &any_principals,
                &any_vtables,
                mentions_tid,
            );
            if !changed {
                continue;
            }
            let verified_res = cur.clone().try_apply_checked_with_interns(
                cow_interns.as_ref(),
                candidate,
                |dst, src| {
                    *dst = src;
                    Ok(())
                },
                |_| (),
            );
            if let Ok((verified, ())) = verified_res {
                if let (Some(updated_ins), Some(out_interns)) =
                    (cow_interns.into_owned(), part_interns.as_deref_mut())
                {
                    out_interns.insert(name.clone(), Arc::new(updated_ins));
                }
                if debug {
                    let path = table.get(name).map_or("", |it| it.debug_path.as_str());
                    if vtable_eq_folds > 0 {
                        eprintln!(
                            "[type_id_fold] r{round} folded {path} (vtable_eq={vtable_eq_folds})"
                        );
                    } else {
                        eprintln!("[type_id_fold] r{round} folded {path}");
                    }
                }
                funcs.insert(name.clone(), Ok(verified));
                touched_fns.insert(name.clone());
                any_fn_changed = true;
            }
        }

        let cur_summaries = const_type_id_fns.len() + const_bool_fns.len() + const_int_fns.len();
        if !any_fn_changed && cur_summaries == prev_summaries {
            break;
        }
    }
    touched_fns
}

#[cfg(test)]
mod tests {
    use super::*;
    use mires_jir_ssa::repr::{BlockTarget, CallLikeThrowingOpKind, FuncBuilder, SwitchCase};
    use mires_object::item::{AllocatorProvider, ItemKind, LinkJir, Linkage, OptimizationInfo};
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, DefinitionId, ItemId, Signature,
    };
    use mires_object::jir::types::{
        IntFacts, JsFacts, JsShape, LayoutFacts, PointerForm, TypeDescriptor,
    };
    use mires_object::object::ItemMap;

    const NO_ORIGIN: OriginId = OriginId(0);

    fn base_desc(id: TypeId, kind: TypeKind, size: u64) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 4)).unwrap()),
            js: JsFacts::plain(id),
        }
    }

    fn int_desc(id: TypeId, signed: bool, bits: u32) -> TypeDescriptor {
        let width = IntWidth::from_bits(bits).unwrap();
        let mut d = base_desc(
            id,
            TypeKind::Integer { signed, width },
            u64::from(width.bytes()),
        );
        d.js.shape = JsShape::Int(IntFacts { signed, width });
        d
    }

    fn ref_desc(id: TypeId, pointee: TypeId) -> TypeDescriptor {
        let mut d = base_desc(
            id,
            TypeKind::Reference {
                pointee,
                mutable: false,
            },
            4,
        );
        d.js.shape = JsShape::Pointer(PointerForm::Thin);
        d
    }

    fn type_id_const(ty: TypeId) -> ConstTree {
        let w = [
            (ty.0 & 0xFFFF_FFFF) as u64,
            ((ty.0 >> 32) & 0xFFFF_FFFF) as u64,
            ((ty.0 >> 64) & 0xFFFF_FFFF) as u64,
            ((ty.0 >> 96) & 0xFFFF_FFFF) as u64,
        ];
        ConstTree::Aggregate(vec![ConstTree::Aggregate(vec![
            ConstTree::Global {
                target: GlobalReference::Type(ty),
                offset: w[0],
            },
            ConstTree::Global {
                target: GlobalReference::Type(ty),
                offset: w[1],
            },
            ConstTree::Global {
                target: GlobalReference::Type(ty),
                offset: w[2],
            },
            ConstTree::Global {
                target: GlobalReference::Type(ty),
                offset: w[3],
            },
        ])])
    }

    fn mk_item(name: &str, crate_name: &str, debug_path: &str, interns: Interns) -> LinkItem {
        let jir = LinkJir::from_summary_with_interns(
            crate::jir::summary::ItemSummary::synthetic_available(JsName::from(name), None),
            std::sync::Arc::new(interns),
        );
        LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: debug_path.to_owned(),
            crate_name: crate_name.to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: OptimizationInfo::default(),
            allocator_provider: AllocatorProvider::default(),
            jir,
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "constructs synthetic JIR-R program for dev TypeId folding"
    )]
    fn folds_dev_cell_ref_type_id_eq_and_short_circuit_helper() {
        const BOOL_TY: TypeId = TypeId(1);
        const TID_TY: TypeId = TypeId(2);
        const REF_TID_TY: TypeId = TypeId(3);
        const TY_A: TypeId = TypeId(0x1111_2222_3333_4444_5555_6666_7777_8888);
        const TY_B: TypeId = TypeId(0x9999_AAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000);
        const I32_TY: TypeId = TypeId(4);

        let make_interns = || {
            let mut interns = Interns::default();
            interns.intern_type(base_desc(BOOL_TY, TypeKind::Bool, 1));
            interns.intern_type(base_desc(TID_TY, TypeKind::Tuple(vec![]), 16));
            interns.intern_type(ref_desc(REF_TID_TY, TID_TY));
            interns.intern_type(int_desc(I32_TY, true, 32));
            interns
        };

        let item_id = |h| ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: h,
            },
            instantiation: u128::from(h),
        };
        let sig = |arguments: Vec<TypeId>, result| {
            let parameters = u16::try_from(arguments.len()).unwrap();
            Signature {
                arguments,
                result,
                abi: AbiSignature {
                    parameters,
                    ..AbiSignature::default()
                },
            }
        };

        let of_a_name = JsName::new("tid_of_a".to_owned());
        let of_b_name = JsName::new("tid_of_b".to_owned());
        let eq_name = JsName::new("core_tid_eq".to_owned());
        let helper_name = JsName::new("use_special_svd2".to_owned());
        let caller_name = JsName::new("svd_try_new".to_owned());

        let mut of_a_b = FuncBuilder::new(item_id(1), sig(vec![], TID_TY));
        let va = of_a_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(type_id_const(TY_A)),
            TID_TY,
            NO_ORIGIN,
        );
        of_a_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(va)));

        let mut of_b_b = FuncBuilder::new(item_id(2), sig(vec![], TID_TY));
        let vb = of_b_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(type_id_const(TY_B)),
            TID_TY,
            NO_ORIGIN,
        );
        of_b_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(vb)));

        // helper(): TypeId::of::<A>() == TypeId::of::<B>() && true
        // Uses dev-style CellStore + BorrowView(&TypeId) + Invoke(<TypeId as PartialEq>::eq).
        let mut h_interns = make_interns();
        let s_of_a = h_interns.intern_str(of_a_name.as_str());
        let s_of_b = h_interns.intern_str(of_b_name.as_str());
        let s_eq = h_interns.intern_str(eq_name.as_str());

        let mut hb = FuncBuilder::new(item_id(3), sig(vec![], BOOL_TY));
        let e = FuncBuilder::ENTRY;
        let b_after_eq = hb.block();
        let b_second = hb.block();
        let b_merge = hb.block();
        let merge_param = hb.block_param(b_merge, BOOL_TY, NO_ORIGIN);
        let b_unwind = hb.block();
        hb.terminate(b_unwind, RTerm::Throw(None));

        let ca = hb.cell(TID_TY, true, NO_ORIGIN);
        let cb = hb.cell(TID_TY, true, NO_ORIGIN);
        hb.effect(e, OpKind::CellAlloc(ca), NO_ORIGIN);
        hb.effect(e, OpKind::CellAlloc(cb), NO_ORIGIN);
        let call_a = hb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(1),
                    link_name: s_of_a,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            TID_TY,
            NO_ORIGIN,
        );
        let call_b = hb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(2),
                    link_name: s_of_b,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            TID_TY,
            NO_ORIGIN,
        );
        hb.effect(
            e,
            OpKind::CellStore {
                cell: ca,
                v: call_a,
            },
            NO_ORIGIN,
        );
        hb.effect(
            e,
            OpKind::CellStore {
                cell: cb,
                v: call_b,
            },
            NO_ORIGIN,
        );
        let ra = hb.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(ca),
                path: vec![],
                mutable: false,
            },
            REF_TID_TY,
            NO_ORIGIN,
        );
        let rb = hb.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cb),
                path: vec![],
                mutable: false,
            },
            REF_TID_TY,
            NO_ORIGIN,
        );
        let eq_res = hb.invoke_op(
            e,
            CallLikeThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(99),
                    link_name: s_eq,
                },
                args: vec![ra, rb],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::TypeIdPartialEq),
            },
            BOOL_TY,
            NO_ORIGIN,
            BlockTarget::bare(b_after_eq),
            BlockTarget::bare(b_unwind),
        );
        let c_false = hb.op(
            b_after_eq,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            BOOL_TY,
            NO_ORIGIN,
        );
        hb.terminate(
            b_after_eq,
            RTerm::Switch {
                scrut: eq_res,
                scrut_ty: BOOL_TY,
                cases: vec![SwitchCase::new(0, BlockTarget::new(b_merge, vec![c_false]))],
                default: BlockTarget::bare(b_second),
            },
        );
        let c_true = hb.op(
            b_second,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            BOOL_TY,
            NO_ORIGIN,
        );
        hb.terminate(
            b_second,
            RTerm::Goto(BlockTarget::new(b_merge, vec![c_true])),
        );
        hb.terminate(b_merge, RTerm::Return(Some(merge_param)));

        // caller(): if use_special_svd2() { Assert(false) } else { return 7 }
        let mut c_interns = make_interns();
        let s_helper = c_interns.intern_str(helper_name.as_str());
        let mut cb_fn = FuncBuilder::new(item_id(4), sig(vec![], I32_TY));
        let ce = FuncBuilder::ENTRY;
        let b_dead = cb_fn.block();
        let b_live = cb_fn.block();
        let cond = cb_fn.op(
            ce,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(3),
                    link_name: s_helper,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            BOOL_TY,
            NO_ORIGIN,
        );
        cb_fn.terminate(
            ce,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: BOOL_TY,
                cases: vec![SwitchCase::bare(0, b_live)],
                default: BlockTarget::bare(b_dead),
            },
        );
        cb_fn.effect(
            b_dead,
            OpKind::Assert {
                cond,
                expected: false,
                msg: crate::jir::repr::RAssertMessage::NullPointer,
                track_caller: CallerLocation::None,
            },
            OriginId(1),
        );
        cb_fn.terminate(b_dead, RTerm::Unreachable);
        let seven = cb_fn.op(
            b_live,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            I32_TY,
            NO_ORIGIN,
        );
        cb_fn.terminate(b_live, RTerm::Return(Some(seven)));

        let mut table = BTreeMap::new();
        table.insert(
            of_a_name.clone(),
            mk_item(
                of_a_name.as_str(),
                "core",
                "core::any::TypeId::of",
                make_interns(),
            ),
        );
        table.insert(
            of_b_name.clone(),
            mk_item(
                of_b_name.as_str(),
                "core",
                "core::any::TypeId::of",
                make_interns(),
            ),
        );
        table.insert(
            eq_name.clone(),
            // Deliberately unrelated crate_name and debug_path: folding must rely solely on
            // canonical `StandardOperation::TypeIdPartialEq`, never string heuristics.
            mk_item(eq_name.as_str(), "app", "app::opaque_eq", make_interns()),
        );
        table.insert(
            helper_name.clone(),
            mk_item(
                helper_name.as_str(),
                "nalgebra",
                "nalgebra::svd::use_special",
                h_interns,
            ),
        );
        table.insert(
            caller_name.clone(),
            mk_item(
                caller_name.as_str(),
                "nalgebra",
                "nalgebra::svd::try_new",
                c_interns,
            ),
        );

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let mut funcs = BTreeMap::new();
        for (name, func) in [
            (of_a_name, of_a_b.finish()),
            (of_b_name, of_b_b.finish()),
            (helper_name, hb.finish()),
            (caller_name.clone(), cb_fn.finish()),
        ] {
            let interns = table[&name].jir.interns().expect("test interns");
            let verified = func
                .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(interns)
                .expect("test func verifies");
            funcs.insert(name, Ok(verified));
        }

        fold_const_type_id_branches(&table, &live, &mut funcs);

        let caller_fn = funcs.get(&caller_name).unwrap().as_ref().unwrap();
        let has_dead_assert = caller_fn
            .blocks
            .iter()
            .flat_map(|b| b.all_ops())
            .any(|op| matches!(op.kind, OpKind::Assert { .. }));
        assert!(
            !has_dead_assert,
            "dead TypeId branch should have been pruned from caller"
        );
    }

    #[test]
    fn extract_const_type_id_handles_first_word_provenance_and_trailing_addresses() {
        let ty = TypeId(0x1122_3344_5566_7788_99aa_bbcc_ddee_ff00);
        let tree = ConstTree::Aggregate(vec![ConstTree::Aggregate(vec![
            ConstTree::Global {
                target: GlobalReference::Type(ty),
                offset: 0xddee_ff00,
            },
            ConstTree::Address(0x99aa_bbcc),
            ConstTree::Address(0x5566_7788),
            ConstTree::Address(0x1122_3344),
        ])]);
        assert_eq!(extract_const_type_id(&tree), Some((ty, ty.0)));

        // Four bare addresses without provenance on word 0 must not be mistaken for a TypeId.
        let bare = ConstTree::Aggregate(vec![
            ConstTree::Address(1),
            ConstTree::Address(2),
            ConstTree::Address(3),
            ConstTree::Address(4),
        ]);
        assert_eq!(extract_const_type_id(&bare), None);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "tests authenticated dyn Any::type_id -> VtableEq folding across Intrinsic, Invoke RefEq/RefNe, extra live use preservation, and mires-interp evaluation"
    )]
    fn folds_authenticated_dyn_any_type_id_eq_and_ne_to_vtable_eq_and_eliminates_virtual_call() {
        use mires_object::jir::semantic::{DirectItemRef, VtableBody};

        const CORE_CRATE: u64 = 7;
        const APP_CRATE: u64 = 42;
        const ANY_DEF: DefinitionId = DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 100,
        };
        const BOOL_TY: TypeId = TypeId(1);
        const TID_TY: TypeId = TypeId(2);
        const REF_TID_TY: TypeId = TypeId(3);
        const DYN_ANY_TY: TypeId = TypeId(4);
        const REF_DYN_ANY_TY: TypeId = TypeId(5);
        const FOO_TY: TypeId = TypeId(0x1111_2222_3333_4444_5555_6666_7777_8888);
        const BAR_TY: TypeId = TypeId(0x9999_AAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000);

        let item_id = |crate_id, h| ItemId {
            definition: DefinitionId {
                crate_id,
                local_hash: h,
            },
            instantiation: u128::from(h),
        };
        let sig = |arguments: Vec<TypeId>, result| {
            let parameters = u16::try_from(arguments.len()).unwrap();
            Signature {
                arguments,
                result,
                abi: AbiSignature {
                    parameters,
                    ..AbiSignature::default()
                },
            }
        };

        let make_interns = |intern_vt_foo: bool| {
            let mut interns = Interns::default();
            interns.intern_type(base_desc(BOOL_TY, TypeKind::Bool, 1));
            let mut tid_desc = base_desc(TID_TY, TypeKind::Tuple(vec![]), 16);
            tid_desc.js.is_indirect = true;
            interns.intern_type(tid_desc);
            interns.intern_type(ref_desc(REF_TID_TY, TID_TY));
            let dyn_name = interns.intern_str("dyn core::any::Any");
            let mut dyn_desc = TypeDescriptor {
                id: DYN_ANY_TY,
                name: Some(dyn_name),
                kind: TypeKind::Dynamic {
                    principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        ANY_DEF,
                    )),
                    auto: vec![],
                },
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
                js: JsFacts::plain(DYN_ANY_TY),
            };
            dyn_desc.js.is_indirect = true;
            interns.intern_type(dyn_desc);
            let mut ref_dyn = base_desc(
                REF_DYN_ANY_TY,
                TypeKind::Reference {
                    pointee: DYN_ANY_TY,
                    mutable: false,
                },
                8,
            );
            ref_dyn.js.shape = JsShape::Pointer(PointerForm::FatDyn);
            interns.intern_type(ref_dyn);
            interns.intern_type(int_desc(FOO_TY, false, 32));
            interns.intern_type(int_desc(BAR_TY, false, 32));
            if intern_vt_foo {
                let _ = interns.intern_str("vt_foo");
            }
            let _ = interns.intern_str("vt_bar");
            interns
        };

        let mk_vtable_item = |name: &str, concrete: TypeId, method_name: &str, h: u64| {
            let mut ins = make_interns(true);
            let m_sym = ins.intern_str(method_name);
            let ins_arc = std::sync::Arc::new(ins);
            let body = Body::Vtable(VtableBody {
                item: item_id(CORE_CRATE, h),
                concrete,
                trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    ANY_DEF,
                )),
                drop_in_place: None,
                size: 4,
                align: std::num::NonZeroU64::new(4).unwrap(),
                methods: vec![VtableMethod::Method(DirectItemRef {
                    item: item_id(CORE_CRATE, h + 100),
                    link_name: m_sym,
                })],
            });
            let mut it = mk_item(name, "core", "vtable::Any", (*ins_arc).clone());
            it.kind = ItemKind::Vtable;
            it.jir = LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from(name),
                    Some(body.item()),
                )
                .with_kind(ItemKind::Vtable),
                body,
                crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                ins_arc,
            );
            it
        };

        // 1. Intrinsic `type_id_eq(Any::type_id(fat), Const(FOO_TY))` -> `VtableEq`, 0 virtual calls.
        let mut ins_intr = make_interns(true);
        let s_tid_eq = ins_intr.intern_str("type_id_eq");
        let mut f_intr =
            FuncBuilder::new(item_id(APP_CRATE, 1), sig(vec![REF_DYN_ANY_TY], BOOL_TY));
        let p_fat = f_intr.param(REF_DYN_ANY_TY, NO_ORIGIN);
        let v_tid = f_intr.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: DYN_ANY_TY,
                },
                args: vec![p_fat],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            TID_TY,
            NO_ORIGIN,
        );
        let v_c = f_intr.op(
            FuncBuilder::ENTRY,
            OpKind::Const(type_id_const(FOO_TY)),
            TID_TY,
            NO_ORIGIN,
        );
        let v_eq = f_intr.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: s_tid_eq,
                types: vec![],
                fallback: None,
                args: vec![v_tid, v_c],
                track_caller: CallerLocation::None,
            },
            BOOL_TY,
            NO_ORIGIN,
        );
        f_intr.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v_eq)));

        // 2. Dev-style `CellStore` + `BorrowView` + `Invoke(TypeIdPartialEq)` -> `VtableEq`, 0 calls.
        let mut ins_dev = make_interns(true);
        let s_ref_eq = ins_dev.intern_str("core_tid_partial_eq");
        let mut f_dev = FuncBuilder::new(item_id(APP_CRATE, 2), sig(vec![REF_DYN_ANY_TY], BOOL_TY));
        let e = FuncBuilder::ENTRY;
        let b_after = f_dev.block();
        let b_unwind = f_dev.block();
        f_dev.terminate(b_unwind, RTerm::Throw(None));
        let p_fat2 = f_dev.param(REF_DYN_ANY_TY, NO_ORIGIN);
        let c_p = f_dev.cell(TID_TY, true, NO_ORIGIN);
        let c_t = f_dev.cell(TID_TY, true, NO_ORIGIN);
        f_dev.effect(e, OpKind::CellAlloc(c_p), NO_ORIGIN);
        f_dev.effect(e, OpKind::CellAlloc(c_t), NO_ORIGIN);
        let v_p2 = f_dev.op(
            e,
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: DYN_ANY_TY,
                },
                args: vec![p_fat2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            TID_TY,
            NO_ORIGIN,
        );
        let v_t2 = f_dev.op(e, OpKind::Const(type_id_const(FOO_TY)), TID_TY, NO_ORIGIN);
        f_dev.effect(e, OpKind::CellStore { cell: c_p, v: v_p2 }, NO_ORIGIN);
        f_dev.effect(e, OpKind::CellStore { cell: c_t, v: v_t2 }, NO_ORIGIN);
        let r_p = f_dev.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_p),
                path: vec![],
                mutable: false,
            },
            REF_TID_TY,
            NO_ORIGIN,
        );
        let r_t = f_dev.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_t),
                path: vec![],
                mutable: false,
            },
            REF_TID_TY,
            NO_ORIGIN,
        );
        let v_eq2 = f_dev.invoke_op(
            e,
            CallLikeThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(CORE_CRATE, 50),
                    link_name: s_ref_eq,
                },
                args: vec![r_t, r_p],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::TypeIdPartialEq),
            },
            BOOL_TY,
            NO_ORIGIN,
            BlockTarget::bare(b_after),
            BlockTarget::bare(b_unwind),
        );
        f_dev.terminate(b_after, RTerm::Return(Some(v_eq2)));

        // 3. `TypeIdPartialNe` -> `VtableEq` + `UnaryOp::Not`, 0 virtual calls.
        let mut ins_ne = make_interns(true);
        let s_ref_ne = ins_ne.intern_str("core_tid_partial_ne");
        let mut f_ne = FuncBuilder::new(item_id(APP_CRATE, 3), sig(vec![REF_DYN_ANY_TY], BOOL_TY));
        let p_fat3 = f_ne.param(REF_DYN_ANY_TY, NO_ORIGIN);
        let v_p3 = f_ne.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: DYN_ANY_TY,
                },
                args: vec![p_fat3],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            TID_TY,
            NO_ORIGIN,
        );
        let v_t3 = f_ne.op(
            FuncBuilder::ENTRY,
            OpKind::Const(type_id_const(FOO_TY)),
            TID_TY,
            NO_ORIGIN,
        );
        let r_p3 = f_ne.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(v_p3),
                path: vec![],
                mutable: false,
            },
            REF_TID_TY,
            NO_ORIGIN,
        );
        let r_t3 = f_ne.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(v_t3),
                path: vec![],
                mutable: false,
            },
            REF_TID_TY,
            NO_ORIGIN,
        );
        let v_ne = f_ne.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(CORE_CRATE, 51),
                    link_name: s_ref_ne,
                },
                args: vec![r_p3, r_t3],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::TypeIdPartialNe),
            },
            BOOL_TY,
            NO_ORIGIN,
        );
        f_ne.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v_ne)));

        // 4. Extra live use of `v_tid`: rewrites comparison to `VtableEq`, keeps virtual call.
        let mut ins_keep = make_interns(true);
        let s_tid_eq_keep = ins_keep.intern_str("type_id_eq");
        let s_sink = ins_keep.intern_str("sink_tid");
        let mut f_keep =
            FuncBuilder::new(item_id(APP_CRATE, 4), sig(vec![REF_DYN_ANY_TY], BOOL_TY));
        let p_fat4 = f_keep.param(REF_DYN_ANY_TY, NO_ORIGIN);
        let v_tid4 = f_keep.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: DYN_ANY_TY,
                },
                args: vec![p_fat4],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            TID_TY,
            NO_ORIGIN,
        );
        f_keep.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(APP_CRATE, 99),
                    link_name: s_sink,
                },
                args: vec![v_tid4],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            NO_ORIGIN,
        );
        let v_c4 = f_keep.op(
            FuncBuilder::ENTRY,
            OpKind::Const(type_id_const(FOO_TY)),
            TID_TY,
            NO_ORIGIN,
        );
        let v_eq4 = f_keep.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: s_tid_eq_keep,
                types: vec![],
                fallback: None,
                args: vec![v_c4, v_tid4],
                track_caller: CallerLocation::None,
            },
            BOOL_TY,
            NO_ORIGIN,
        );
        f_keep.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v_eq4)));

        // Authenticated `core` marker item so `StdCrateIndex::discover` authenticates `CORE_CRATE`.
        let core_eq_body = Body::Function(mires_object::jir::semantic::FnBody {
            item: item_id(CORE_CRATE, 50),
            locals: mires_object::index_vec::IndexVec::new(),
            blocks: mires_object::index_vec::IndexVec::new(),
            semantic: BodySemantic::Standard(StandardOperation::TypeIdPartialEq),
            signature: sig(vec![REF_TID_TY, REF_TID_TY], BOOL_TY),
        });
        let core_eq_ins = std::sync::Arc::new(make_interns(true));
        let mut core_eq_item = mk_item(
            "core_tid_partial_eq",
            "core",
            "core::any::TypeId::eq",
            (*core_eq_ins).clone(),
        );
        core_eq_item.jir = LinkJir::from_decoded(
            crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from("core_tid_partial_eq"),
                Some(core_eq_body.item()),
            ),
            core_eq_body,
            crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
            core_eq_ins,
        );

        let mut table = BTreeMap::new();
        table.insert(JsName::from("core_tid_partial_eq"), core_eq_item);
        table.insert(
            JsName::from("vt_foo"),
            mk_vtable_item("vt_foo", FOO_TY, "type_id_foo", 10),
        );
        table.insert(
            JsName::from("vt_bar"),
            mk_vtable_item("vt_bar", BAR_TY, "type_id_bar", 11),
        );
        table.insert(
            JsName::from("is_foo_intr"),
            mk_item("is_foo_intr", "app", "app::is_foo_intr", ins_intr),
        );
        table.insert(
            JsName::from("is_foo_dev"),
            mk_item("is_foo_dev", "app", "app::is_foo_dev", ins_dev),
        );
        table.insert(
            JsName::from("is_not_foo"),
            mk_item("is_not_foo", "app", "app::is_not_foo", ins_ne),
        );
        table.insert(
            JsName::from("is_foo_keep"),
            mk_item("is_foo_keep", "app", "app::is_foo_keep", ins_keep),
        );

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        let mut funcs = BTreeMap::new();
        for (name, func) in [
            (JsName::from("is_foo_intr"), f_intr.finish()),
            (JsName::from("is_foo_dev"), f_dev.finish()),
            (JsName::from("is_not_foo"), f_ne.finish()),
            (JsName::from("is_foo_keep"), f_keep.finish()),
        ] {
            let ins = table[&name].jir.interns().expect("interns");
            let verified = func
                .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(ins)
                .expect("verifies");
            funcs.insert(name, Ok(verified));
        }

        fold_const_type_id_branches(&table, &live, &mut funcs);

        for name in ["is_foo_intr", "is_foo_dev", "is_not_foo"] {
            let f = funcs.get(name).unwrap().as_ref().unwrap();
            let ins = table[name].jir.interns().unwrap();
            let has_vtable_eq = f.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
                matches!(
                    op.kind,
                    OpKind::VtableEq { vtable, .. } if ins.str(vtable) == Some("vt_foo")
                )
            });
            let has_virtual = f.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
                matches!(
                    op.kind,
                    OpKind::Call {
                        callee: RCallee::Virtual { .. },
                        ..
                    }
                )
            });
            assert!(has_vtable_eq, "{name} must rewrite to VtableEq(vt_foo)");
            assert!(
                !has_virtual,
                "{name} must eliminate the dead Any::type_id virtual call"
            );
        }

        // Extra live use: VtableEq emitted AND virtual call preserved.
        let keep_f = funcs.get("is_foo_keep").unwrap().as_ref().unwrap();
        let keep_ins = table["is_foo_keep"].jir.interns().unwrap();
        assert!(keep_f.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
            matches!(
                op.kind,
                OpKind::VtableEq { vtable, .. } if keep_ins.str(vtable) == Some("vt_foo")
            )
        }));
        assert!(keep_f.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
            matches!(
                op.kind,
                OpKind::Call {
                    callee: RCallee::Virtual { .. },
                    ..
                }
            )
        }));

        // Evaluate folded `is_foo_intr`, `is_foo_dev`, and `is_not_foo` in `mires-interp` after
        // `dce::run` removes the now-dead `Const(TypeId)` + cell scaffolding, with NO callees.
        for (fn_name, expect_foo, expect_bar) in [
            ("is_foo_intr", true, false),
            ("is_foo_dev", true, false),
            ("is_not_foo", false, true),
        ] {
            let mut eval_fn = funcs
                .get(fn_name)
                .unwrap()
                .as_ref()
                .unwrap()
                .as_func()
                .clone();
            let ins = table[fn_name].jir.interns().unwrap();
            crate::opt::dce::run(&mut eval_fn, &ins.types);
            eval_fn
                .verify(&ins.types)
                .expect("folded + DCE function verifies");
            let vt_foo_id = ins.str_id("vt_foo").unwrap();
            let vt_bar_id = ins.str_id("vt_bar").unwrap();
            for (vt_sym, expected) in [(vt_foo_id, expect_foo), (vt_bar_id, expect_bar)] {
                let mut heap = mires_interp::Heap::new();
                let loc = heap.alloc(mires_interp::Value::from_int(
                    0,
                    mires_interp::IntWidth::W32,
                    false,
                ));
                let fat_val = mires_interp::Value::Dyn {
                    data: mires_interp::Location::root(loc),
                    vtable: vt_sym,
                };
                let hook = |_: &mires_object::jir::semantic::DirectItemRef,
                            _: Vec<mires_interp::Value>| {
                    Err(mires_interp::Trap::Hook("unexpected call".to_owned()))
                };
                let hooks = mires_interp::Hooks::new(&hook);
                let mut interp = mires_interp::ReprInterpreter::new(
                    &eval_fn, &ins.types, ins, &hooks, &mut heap,
                );
                let out = interp
                    .run(vec![fat_val])
                    .expect("folded VtableEq function evaluates cleanly with zero calls");
                assert_eq!(
                    out,
                    mires_interp::Value::Bool(expected),
                    "{fn_name} mismatch for vtable {vt_sym:?}"
                );
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers fail-closed negatives: spoofed Any trait, duplicate vtables, &str-carrying concrete type, non-interned vtable, dead/absent vtable, and repr(transparent) wrapper"
    )]
    fn dyn_any_vtable_eq_fold_fails_closed_on_hazards() {
        use mires_object::jir::semantic::{DirectItemRef, VtableBody};
        use mires_object::jir::types::{
            FieldDescriptor, FieldKey, NominalAbi, PinnedBoundary, StructMeta,
        };

        const CORE_CRATE: u64 = 7;
        const SPOOF_CRATE: u64 = 99;
        const ANY_DEF: DefinitionId = DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 100,
        };
        const SPOOF_ANY_DEF: DefinitionId = DefinitionId {
            crate_id: SPOOF_CRATE,
            local_hash: 100,
        };
        const BOOL_TY: TypeId = TypeId(1);
        const TID_TY: TypeId = TypeId(2);
        const DYN_ANY_TY: TypeId = TypeId(4);
        const REF_DYN_ANY_TY: TypeId = TypeId(5);
        const DYN_SPOOF_TY: TypeId = TypeId(6);
        const REF_DYN_SPOOF_TY: TypeId = TypeId(7);
        const FOO_TY: TypeId = TypeId(0x1111_2222_3333_4444_5555_6666_7777_8888);
        const DUP_TY: TypeId = TypeId(0x2222_3333_4444_5555_6666_7777_8888_9999);
        const ABSENT_TY: TypeId = TypeId(0x3333_4444_5555_6666_7777_8888_9999_AAAA);
        const TRANSPARENT_FOO_TY: TypeId = TypeId(0x4444_5555_6666_7777_8888_9999_AAAA_BBBB);
        const STR_TY: TypeId = TypeId(10);
        const REF_STR_TY: TypeId = TypeId(11);
        const HAS_STR_TY: TypeId = TypeId(0x5555_6666_7777_8888_9999_AAAA_BBBB_CCCC);

        let item_id = |crate_id, h| ItemId {
            definition: DefinitionId {
                crate_id,
                local_hash: h,
            },
            instantiation: u128::from(h),
        };
        let sig = |arguments: Vec<TypeId>, result| {
            let parameters = u16::try_from(arguments.len()).unwrap();
            Signature {
                arguments,
                result,
                abi: AbiSignature {
                    parameters,
                    ..AbiSignature::default()
                },
            }
        };

        let make_interns = |intern_vt_foo: bool| {
            let mut interns = Interns::default();
            interns.intern_type(base_desc(BOOL_TY, TypeKind::Bool, 1));
            let mut tid_desc = base_desc(TID_TY, TypeKind::Tuple(vec![]), 16);
            tid_desc.js.is_indirect = true;
            interns.intern_type(tid_desc);
            let dyn_name = interns.intern_str("dyn core::any::Any");
            for (dyn_id, ref_id, def) in [
                (DYN_ANY_TY, REF_DYN_ANY_TY, ANY_DEF),
                (DYN_SPOOF_TY, REF_DYN_SPOOF_TY, SPOOF_ANY_DEF),
            ] {
                let mut d = TypeDescriptor {
                    id: dyn_id,
                    name: Some(dyn_name),
                    kind: TypeKind::Dynamic {
                        principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(def)),
                        auto: vec![],
                    },
                    layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
                    js: JsFacts::plain(dyn_id),
                };
                d.js.is_indirect = true;
                interns.intern_type(d);
                let mut r = base_desc(
                    ref_id,
                    TypeKind::Reference {
                        pointee: dyn_id,
                        mutable: false,
                    },
                    8,
                );
                r.js.shape = JsShape::Pointer(PointerForm::FatDyn);
                interns.intern_type(r);
            }
            interns.intern_type(int_desc(FOO_TY, false, 32));
            interns.intern_type(int_desc(DUP_TY, false, 32));
            interns.intern_type(int_desc(ABSENT_TY, false, 32));
            // `#[repr(transparent)] struct TransparentFoo(Foo)` whose `peeled == FOO_TY`.
            let s_tf = interns.intern_str("TransparentFoo");
            let mut tf_desc = base_desc(
                TRANSPARENT_FOO_TY,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: SPOOF_CRATE,
                        local_hash: 77,
                    },
                    args: vec![],
                    abi: NominalAbi::Transparent,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_tf,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: FOO_TY,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                4,
            );
            tf_desc.js.peeled = FOO_TY;
            interns.intern_type(tf_desc);

            interns.intern_type(TypeDescriptor {
                id: STR_TY,
                name: None,
                kind: TypeKind::Str,
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
                js: JsFacts::plain(STR_TY),
            });
            interns.intern_type(ref_desc(REF_STR_TY, STR_TY));
            let s_hs = interns.intern_str("HasStr");
            let s_f0 = interns.intern_str("s");
            interns.intern_type(base_desc(
                HAS_STR_TY,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: SPOOF_CRATE,
                        local_hash: 78,
                    },
                    args: vec![],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_hs,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: REF_STR_TY,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                8,
            ));

            if intern_vt_foo {
                let _ = interns.intern_str("vt_foo");
            }
            let _ = interns.intern_str("vt_dup_1");
            let _ = interns.intern_str("vt_dup_2");
            let _ = interns.intern_str("vt_has_str");
            let _ = interns.intern_str("vt_spoof");
            interns
        };

        let mk_vtable = |name: &str, crate_id: u64, def: DefinitionId, concrete: TypeId, h: u64| {
            let mut ins = make_interns(true);
            let m_sym = ins.intern_str("tid_method");
            let ins_arc = std::sync::Arc::new(ins);
            let body = Body::Vtable(VtableBody {
                item: item_id(crate_id, h),
                concrete,
                trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(def)),
                drop_in_place: None,
                size: 4,
                align: std::num::NonZeroU64::new(4).unwrap(),
                methods: vec![VtableMethod::Method(DirectItemRef {
                    item: item_id(crate_id, h + 100),
                    link_name: m_sym,
                })],
            });
            let mut it = mk_item(name, "core", "vtable::Any", (*ins_arc).clone());
            it.kind = ItemKind::Vtable;
            it.jir = LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from(name),
                    Some(body.item()),
                )
                .with_kind(ItemKind::Vtable),
                body,
                crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                ins_arc,
            );
            it
        };

        let mk_check_fn = |h: u64,
                           recv_ty: TypeId,
                           ref_recv_ty: TypeId,
                           const_ty: TypeId,
                           intern_vt_foo: bool| {
            let mut ins = make_interns(intern_vt_foo);
            let s_eq = ins.intern_str("type_id_eq");
            let mut b = FuncBuilder::new(item_id(SPOOF_CRATE, h), sig(vec![ref_recv_ty], BOOL_TY));
            let p_fat = b.param(ref_recv_ty, NO_ORIGIN);
            let v_tid = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: recv_ty,
                    },
                    args: vec![p_fat],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                TID_TY,
                NO_ORIGIN,
            );
            let v_c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(type_id_const(const_ty)),
                TID_TY,
                NO_ORIGIN,
            );
            let v_eq = b.op(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_eq,
                    types: vec![],
                    fallback: None,
                    args: vec![v_tid, v_c],
                    track_caller: CallerLocation::None,
                },
                BOOL_TY,
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v_eq)));
            (ins, b.finish())
        };

        let mut table = BTreeMap::new();
        // Authenticated core marker item (`CORE_CRATE` only, NOT `SPOOF_CRATE`).
        let core_eq_body = Body::Function(mires_object::jir::semantic::FnBody {
            item: item_id(CORE_CRATE, 50),
            locals: mires_object::index_vec::IndexVec::new(),
            blocks: mires_object::index_vec::IndexVec::new(),
            semantic: BodySemantic::Standard(StandardOperation::TypeIdEq),
            signature: sig(vec![TID_TY, TID_TY], BOOL_TY),
        });
        let core_eq_ins = std::sync::Arc::new(make_interns(true));
        let mut core_eq_item = mk_item(
            "core_tid_eq_auth",
            "core",
            "core::intrinsics::type_id_eq",
            (*core_eq_ins).clone(),
        );
        core_eq_item.jir = LinkJir::from_decoded(
            crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from("core_tid_eq_auth"),
                Some(core_eq_body.item()),
            ),
            core_eq_body,
            crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
            core_eq_ins,
        );
        table.insert(JsName::from("core_tid_eq_auth"), core_eq_item);

        table.insert(
            JsName::from("vt_foo"),
            mk_vtable("vt_foo", CORE_CRATE, ANY_DEF, FOO_TY, 1),
        );
        table.insert(
            JsName::from("vt_dup_1"),
            mk_vtable("vt_dup_1", CORE_CRATE, ANY_DEF, DUP_TY, 2),
        );
        table.insert(
            JsName::from("vt_dup_2"),
            mk_vtable("vt_dup_2", CORE_CRATE, ANY_DEF, DUP_TY, 3),
        );
        table.insert(
            JsName::from("vt_has_str"),
            mk_vtable("vt_has_str", CORE_CRATE, ANY_DEF, HAS_STR_TY, 4),
        );
        table.insert(
            JsName::from("vt_spoof"),
            mk_vtable("vt_spoof", SPOOF_CRATE, SPOOF_ANY_DEF, FOO_TY, 5),
        );

        let cases = [
            (
                "neg_spoof_trait",
                DYN_SPOOF_TY,
                REF_DYN_SPOOF_TY,
                FOO_TY,
                true,
                10,
            ),
            (
                "neg_dup_vtable",
                DYN_ANY_TY,
                REF_DYN_ANY_TY,
                DUP_TY,
                true,
                11,
            ),
            (
                "neg_has_str",
                DYN_ANY_TY,
                REF_DYN_ANY_TY,
                HAS_STR_TY,
                true,
                12,
            ),
            (
                "neg_not_interned",
                DYN_ANY_TY,
                REF_DYN_ANY_TY,
                FOO_TY,
                false,
                13,
            ),
            (
                "neg_absent_vt",
                DYN_ANY_TY,
                REF_DYN_ANY_TY,
                ABSENT_TY,
                true,
                14,
            ),
            (
                "neg_transparent",
                DYN_ANY_TY,
                REF_DYN_ANY_TY,
                TRANSPARENT_FOO_TY,
                true,
                15,
            ),
        ];

        let mut funcs = BTreeMap::new();
        for (name, recv_ty, ref_recv_ty, const_ty, intern_vt_foo, h) in cases {
            let (ins, func) = mk_check_fn(h, recv_ty, ref_recv_ty, const_ty, intern_vt_foo);
            table.insert(
                JsName::from(name),
                mk_item(name, "core", "user::check", ins),
            );
            let verified = func
                .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(
                    table[name].jir.interns().unwrap(),
                )
                .expect("verifies");
            funcs.insert(JsName::from(name), Ok(verified));
        }

        let live: BTreeSet<JsName> = table.keys().cloned().collect();
        fold_const_type_id_branches(&table, &live, &mut funcs);

        for (name, ..) in cases {
            let f = funcs.get(name).unwrap().as_ref().unwrap();
            let has_vtable_eq = f
                .blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .any(|op| matches!(op.kind, OpKind::VtableEq { .. }));
            let has_virtual = f.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
                matches!(
                    op.kind,
                    OpKind::Call {
                        callee: RCallee::Virtual { .. },
                        ..
                    }
                )
            });
            assert!(
                !has_vtable_eq,
                "{name} MUST fail closed and NOT emit VtableEq"
            );
            assert!(
                has_virtual,
                "{name} MUST keep the virtual Any::type_id call"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers !fat_str string-carrying Any vtables, ThinSummaryKind::Vtable cross-partition folding, transactional CoW interns, and fail-closed negatives"
    )]
    fn thin_lto_cross_cgu_and_non_fat_str_any_vtables_fold_and_fail_closed() {
        use mires_object::jir::semantic::{Body, DirectItemRef, VtableBody, VtableMethod};
        use mires_object::jir::summary::{ThinFlags, ThinSummary, ThinSummaryKind, ThinVtableFact};
        use mires_object::jir::types::{AdtKind, FieldDescriptor, FieldKey, StructMeta};

        const CORE_CRATE: u64 = 7;
        const USER_CRATE: u64 = 99;
        const ANY_DEF: DefinitionId = DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 1,
        };
        const STR_TY: TypeId = TypeId(2);
        const REF_STR_TY: TypeId = TypeId(3);
        const BOOL_TY: TypeId = TypeId(4);
        const TID_TY: TypeId = TypeId(5);
        const DYN_ANY_TY: TypeId = TypeId(6);
        const REF_DYN_ANY_TY: TypeId = TypeId(7);
        const HAS_STR_TY: TypeId = TypeId(10);
        const THIN_OK_TY: TypeId = TypeId(11);
        const THIN_DUP_TY: TypeId = TypeId(12);
        const THIN_DEAD_TY: TypeId = TypeId(13);
        const THIN_FSTR_TY: TypeId = TypeId(14);
        const THIN_MULTI_TY: TypeId = TypeId(15);

        let item_id = |crate_id, h| ItemId {
            definition: DefinitionId {
                crate_id,
                local_hash: h,
            },
            instantiation: u128::from(h),
        };
        let sig = |arguments: Vec<TypeId>, result| {
            let parameters = u16::try_from(arguments.len()).unwrap();
            Signature {
                arguments,
                result,
                abi: AbiSignature {
                    parameters,
                    ..AbiSignature::default()
                },
            }
        };

        let make_interns = || {
            let mut interns = Interns::default();
            let s_dyn_any = interns.intern_str("dyn core::any::Any");
            let s_has_str = interns.intern_str("HasStr");
            let s_f0 = interns.intern_str("s");
            interns.intern_type(base_desc(STR_TY, TypeKind::Str, 0));
            interns.intern_type(ref_desc(REF_STR_TY, STR_TY));
            interns.intern_type(base_desc(BOOL_TY, TypeKind::Bool, 1));
            let mut tid_desc = base_desc(TID_TY, TypeKind::Tuple(vec![]), 16);
            tid_desc.js.is_indirect = true;
            interns.intern_type(tid_desc);
            let mut dyn_any = TypeDescriptor {
                id: DYN_ANY_TY,
                name: Some(s_dyn_any),
                kind: TypeKind::Dynamic {
                    principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        ANY_DEF,
                    )),
                    auto: Vec::new(),
                },
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
                js: JsFacts::plain(DYN_ANY_TY),
            };
            dyn_any.js.is_indirect = true;
            interns.intern_type(dyn_any);
            let mut ref_dyn = base_desc(
                REF_DYN_ANY_TY,
                TypeKind::Reference {
                    pointee: DYN_ANY_TY,
                    mutable: false,
                },
                8,
            );
            ref_dyn.js.shape = JsShape::Pointer(PointerForm::FatDyn);
            interns.intern_type(ref_dyn);
            interns.intern_type(base_desc(
                HAS_STR_TY,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: USER_CRATE,
                        local_hash: 10,
                    },
                    args: Vec::new(),
                    abi: mires_object::jir::types::NominalAbi::Rust,
                    boundary: mires_object::jir::types::PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_has_str,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: REF_STR_TY,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                8,
            ));
            for ty in [
                THIN_OK_TY,
                THIN_DUP_TY,
                THIN_DEAD_TY,
                THIN_FSTR_TY,
                THIN_MULTI_TY,
            ] {
                interns.intern_type(int_desc(ty, false, 32));
            }
            interns
        };

        let mk_decoded_vt = |name: &str, concrete: TypeId, h: u64| {
            let mut ins = make_interns();
            let m_sym = ins.intern_str("core_any_type_id");
            let ins_arc = Arc::new(ins);
            let body = Body::Vtable(VtableBody {
                item: item_id(CORE_CRATE, h),
                concrete,
                trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    ANY_DEF,
                )),
                drop_in_place: None,
                size: 8,
                align: std::num::NonZeroU64::new(4).unwrap(),
                methods: vec![VtableMethod::Method(DirectItemRef {
                    item: item_id(CORE_CRATE, h + 100),
                    link_name: m_sym,
                })],
            });
            let mut it = mk_item(name, "core", "vtable::Any", (*ins_arc).clone());
            it.kind = ItemKind::Vtable;
            it.jir = LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from(name),
                    Some(body.item()),
                )
                .with_kind(ItemKind::Vtable),
                body,
                crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                ins_arc,
            );
            it
        };

        let mk_thin_vt = |name: &str, concrete: TypeId, methods: Vec<Option<JsName>>, h: u64| {
            let summary = crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(item_id(CORE_CRATE, h)),
            )
            .with_kind(ItemKind::Vtable)
            .with_thin(Some(ThinSummary::new(
                ThinFlags::EMPTY,
                0,
                ThinSummaryKind::Vtable(ThinVtableFact {
                    concrete,
                    trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        ANY_DEF,
                    )),
                    methods,
                }),
            )));
            let mut it = mk_item(name, "user", &format!("vtable::{name}"), Interns::default());
            it.kind = ItemKind::Vtable;
            it.jir = LinkJir::SummaryOnly {
                summary: Arc::new(summary),
                linked_interns: None,
            };
            it
        };

        let mk_check_fn = |h: u64, const_ty: TypeId| {
            let mut ins = make_interns();
            let s_eq = ins.intern_str("type_id_eq");
            let mut b =
                FuncBuilder::new(item_id(USER_CRATE, h), sig(vec![REF_DYN_ANY_TY], BOOL_TY));
            let p_fat = b.param(REF_DYN_ANY_TY, NO_ORIGIN);
            let v_tid = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: DYN_ANY_TY,
                    },
                    args: vec![p_fat],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                TID_TY,
                NO_ORIGIN,
            );
            let v_c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(type_id_const(const_ty)),
                TID_TY,
                NO_ORIGIN,
            );
            let v_eq = b.op(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_eq,
                    types: vec![],
                    fallback: None,
                    args: vec![v_tid, v_c],
                    track_caller: CallerLocation::None,
                },
                BOOL_TY,
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v_eq)));
            (ins, b.finish())
        };

        let mut table = BTreeMap::new();
        table.insert(
            JsName::from("vt_has_str"),
            mk_decoded_vt("vt_has_str", HAS_STR_TY, 1),
        );
        table.insert(
            JsName::from("vt_thin_ok"),
            mk_thin_vt(
                "vt_thin_ok",
                THIN_OK_TY,
                vec![Some(JsName::from("tid_m"))],
                2,
            ),
        );
        table.insert(
            JsName::from("vt_thin_dup_1"),
            mk_thin_vt(
                "vt_thin_dup_1",
                THIN_DUP_TY,
                vec![Some(JsName::from("tid_m"))],
                3,
            ),
        );
        table.insert(
            JsName::from("vt_thin_dup_2"),
            mk_thin_vt(
                "vt_thin_dup_2",
                THIN_DUP_TY,
                vec![Some(JsName::from("tid_m"))],
                4,
            ),
        );
        table.insert(
            JsName::from("vt_thin_dead"),
            mk_thin_vt(
                "vt_thin_dead",
                THIN_DEAD_TY,
                vec![Some(JsName::from("tid_m"))],
                5,
            ),
        );
        table.insert(
            JsName::from("vt_thin_fstr$fstr"),
            mk_thin_vt(
                "vt_thin_fstr$fstr",
                THIN_FSTR_TY,
                vec![Some(JsName::from("tid_m"))],
                6,
            ),
        );
        table.insert(
            JsName::from("vt_thin_multi"),
            mk_thin_vt(
                "vt_thin_multi",
                THIN_MULTI_TY,
                vec![Some(JsName::from("m0")), Some(JsName::from("m1"))],
                7,
            ),
        );

        // Authenticate `CORE_CRATE` exclusively via `ItemIndex` (simulating ThinLTO where core
        // std-op functions are `SummaryOnly` in another partition).
        let mut item_index = crate::lower::js::host::ItemIndex::new();
        item_index.insert(
            item_id(CORE_CRATE, 500),
            crate::lower::js::host::ItemEntry {
                name: "core_tid_eq".to_owned(),
                params: Some(2),
                result: Some(BOOL_TY),
                arguments: vec![TID_TY, TID_TY],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::TypeIdEq),
            },
        );

        let fn_cases = [
            ("check_has_str", HAS_STR_TY, 20),
            ("check_thin_ok", THIN_OK_TY, 21),
            ("check_thin_dup", THIN_DUP_TY, 22),
            ("check_thin_dead", THIN_DEAD_TY, 23),
            ("check_thin_fstr", THIN_FSTR_TY, 24),
            ("check_thin_multi", THIN_MULTI_TY, 25),
        ];
        let mut part_scope = BTreeSet::new();
        let mut base_funcs = BTreeMap::new();
        for (name, const_ty, h) in fn_cases {
            let (ins, func) = mk_check_fn(h, const_ty);
            assert!(
                ins.str_id("vt_has_str").is_none() && ins.str_id("vt_thin_ok").is_none(),
                "caller interns must initially lack cross-CGU vtable symbols"
            );
            table.insert(JsName::from(name), mk_item(name, "user", name, ins));
            let verified = func
                .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(
                    table[name].jir.interns().unwrap(),
                )
                .expect("verifies");
            part_scope.insert(JsName::from(name));
            base_funcs.insert(JsName::from(name), Ok(verified));
        }
        // `live_vtables` contains all live vtables EXCEPT `vt_thin_dead`. Notice `part_scope`
        // contains ONLY functions (matching ThinLTO `phase_o.rs`).
        let live_vtables: BTreeSet<JsName> = [
            "vt_has_str",
            "vt_thin_ok",
            "vt_thin_dup_1",
            "vt_thin_dup_2",
            "vt_thin_fstr$fstr",
            "vt_thin_multi",
        ]
        .into_iter()
        .map(JsName::from)
        .collect();

        // 1. `!may_split_fstr_vtables` with CoW `part_interns`:
        //    BOTH `check_has_str` (string-carrying concrete type) AND `check_thin_ok` (undecoded
        //    cross-partition `ThinSummaryKind::Vtable`, uninterned in caller) fold to `VtableEq`!
        let mut funcs_non_fat = base_funcs.clone();
        let mut part_interns = BTreeMap::new();
        let touched = fold_const_type_id_branches_with_interns(
            &table,
            &part_scope,
            &mut part_interns,
            &mut funcs_non_fat,
            AnyVtableFoldConfig {
                may_split_fstr_vtables: false,
                live_vtables: Some(&live_vtables),
                items: Some(&item_index),
            },
        );
        for (name, expected_vt) in [
            ("check_has_str", "vt_has_str"),
            ("check_thin_ok", "vt_thin_ok"),
        ] {
            assert!(touched.contains(name), "{name} must be reported touched");
            let updated_ins = part_interns
                .get(name)
                .expect("cross-CGU vtable symbol must be lazily interned into part_interns");
            let f = funcs_non_fat.get(name).unwrap().as_ref().unwrap();
            let has_expected = f.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
                matches!(
                    op.kind,
                    OpKind::VtableEq { vtable, .. } if updated_ins.str(vtable) == Some(expected_vt)
                )
            });
            let has_virtual = f.blocks.iter().flat_map(|b| b.all_ops()).any(|op| {
                matches!(
                    op.kind,
                    OpKind::Call {
                        callee: RCallee::Virtual { .. },
                        ..
                    }
                )
            });
            assert!(
                has_expected && !has_virtual,
                "{name} must fold to VtableEq({expected_vt}) with dead virtual call removed"
            );
        }
        // Fail-closed negatives under `!may_split_fstr_vtables`:
        for neg in [
            "check_thin_dup",
            "check_thin_dead",
            "check_thin_fstr",
            "check_thin_multi",
        ] {
            let f = funcs_non_fat.get(neg).unwrap().as_ref().unwrap();
            let has_vt_eq = f
                .blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .any(|op| matches!(op.kind, OpKind::VtableEq { .. }));
            assert!(!has_vt_eq, "{neg} MUST fail closed and NOT emit VtableEq");
            assert!(
                !part_interns.contains_key(neg),
                "unchanged {neg} must not allocate cloned interns"
            );
        }

        // 2. `may_split_fstr_vtables = true`: BOTH `check_has_str` and `check_thin_ok` MUST fail
        //    closed because `fat_region` may split `$fstr` vtables!
        let mut funcs_fat = base_funcs;
        let mut fat_interns = BTreeMap::new();
        let touched_fat = fold_const_type_id_branches_with_interns(
            &table,
            &part_scope,
            &mut fat_interns,
            &mut funcs_fat,
            AnyVtableFoldConfig {
                may_split_fstr_vtables: true,
                live_vtables: Some(&live_vtables),
                items: Some(&item_index),
            },
        );
        assert!(
            touched_fat.is_empty() && fat_interns.is_empty(),
            "may_split_fstr_vtables=true MUST fail closed on &str-carrying and thin vtables"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies VtableEq fails closed on primary-supertrait subtrait upcasts (direct, Box, and ThinLTO cross-partition vtable) while keeping auto-trait-strip upcasts eligible"
    )]
    fn dyn_any_vtable_eq_fails_closed_on_subtrait_upcast_and_preserves_auto_trait_strip() {
        use mires_object::jir::semantic::{Body, DirectItemRef, VtableBody, VtableMethod};
        use mires_object::jir::summary::{ThinFlags, ThinSummary, ThinSummaryKind, ThinVtableFact};
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, NominalAbi, PinnedBoundary, StructMeta,
        };

        const CORE_CRATE: u64 = 7;
        const USER_CRATE: u64 = 42;
        const ANY_DEF: DefinitionId = DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 1,
        };
        const SEND_DEF: DefinitionId = DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 2,
        };
        const SHAPE_DEF: DefinitionId = DefinitionId {
            crate_id: USER_CRATE,
            local_hash: 3,
        };
        const BOOL_TY: TypeId = TypeId(1);
        const TID_TY: TypeId = TypeId(2);
        const DYN_ANY_TY: TypeId = TypeId(3);
        const REF_DYN_ANY_TY: TypeId = TypeId(4);
        const DYN_ANY_SEND_TY: TypeId = TypeId(5);
        const REF_DYN_ANY_SEND_TY: TypeId = TypeId(6);
        const DYN_SHAPE_TY: TypeId = TypeId(7);
        const REF_DYN_SHAPE_TY: TypeId = TypeId(8);
        const BOX_DYN_SHAPE_TY: TypeId = TypeId(9);
        const BOX_DYN_ANY_TY: TypeId = TypeId(10);
        const SQ_TY: TypeId = TypeId(11);
        const CIRCLE_TY: TypeId = TypeId(12);

        let item_id = |crate_id, h| ItemId {
            definition: DefinitionId {
                crate_id,
                local_hash: h,
            },
            instantiation: u128::from(h),
        };
        let sig = |arguments: Vec<TypeId>, result| {
            let parameters = u16::try_from(arguments.len()).unwrap();
            Signature {
                arguments,
                result,
                abi: AbiSignature {
                    parameters,
                    ..AbiSignature::default()
                },
            }
        };

        let make_interns = || {
            let mut interns = Interns::default();
            let s_dyn_any = interns.intern_str("dyn core::any::Any");
            let s_dyn_any_send = interns.intern_str("dyn core::any::Any + Send");
            let s_dyn_shape = interns.intern_str("dyn Shape");
            let s_box = interns.intern_str("Box");
            let s_ptr = interns.intern_str("ptr");
            interns.intern_type(base_desc(BOOL_TY, TypeKind::Bool, 1));
            let mut tid_desc = base_desc(TID_TY, TypeKind::Tuple(vec![]), 16);
            tid_desc.js.is_indirect = true;
            interns.intern_type(tid_desc);
            for (dyn_id, ref_id, name, principal, auto) in [
                (DYN_ANY_TY, REF_DYN_ANY_TY, s_dyn_any, ANY_DEF, Vec::new()),
                (
                    DYN_ANY_SEND_TY,
                    REF_DYN_ANY_SEND_TY,
                    s_dyn_any_send,
                    ANY_DEF,
                    vec![SEND_DEF],
                ),
                (
                    DYN_SHAPE_TY,
                    REF_DYN_SHAPE_TY,
                    s_dyn_shape,
                    SHAPE_DEF,
                    Vec::new(),
                ),
            ] {
                let mut d = TypeDescriptor {
                    id: dyn_id,
                    name: Some(name),
                    kind: TypeKind::Dynamic {
                        principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                            principal,
                        )),
                        auto,
                    },
                    layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
                    js: JsFacts::plain(dyn_id),
                };
                d.js.is_indirect = true;
                interns.intern_type(d);
                let mut r = base_desc(
                    ref_id,
                    TypeKind::Reference {
                        pointee: dyn_id,
                        mutable: false,
                    },
                    8,
                );
                r.js.shape = JsShape::Pointer(PointerForm::FatDyn);
                interns.intern_type(r);
            }
            for (box_id, ref_id, arg_ty, h) in [
                (BOX_DYN_SHAPE_TY, REF_DYN_SHAPE_TY, DYN_SHAPE_TY, 40u64),
                (BOX_DYN_ANY_TY, REF_DYN_ANY_TY, DYN_ANY_TY, 41u64),
            ] {
                interns.intern_type(base_desc(
                    box_id,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: CORE_CRATE,
                            local_hash: h,
                        },
                        args: vec![arg_ty],
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: s_box,
                            fields: mires_object::index_vec::IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_ptr),
                                    ty: ref_id,
                                    offset: 0,
                                },
                            ]),
                            meta: StructMeta::default(),
                        },
                    },
                    8,
                ));
            }
            interns.intern_type(int_desc(SQ_TY, false, 32));
            interns.intern_type(int_desc(CIRCLE_TY, false, 32));
            let _ = interns.intern_str("vt_sq_any");
            let _ = interns.intern_str("vt_circle_any");
            interns
        };

        let mk_thin_vt = |name: &str,
                          concrete: TypeId,
                          trait_ref: DefinitionId,
                          methods: Vec<Option<JsName>>,
                          h: u64| {
            let summary = crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(item_id(USER_CRATE, h)),
            )
            .with_kind(ItemKind::Vtable)
            .with_thin(Some(ThinSummary::new(
                ThinFlags::EMPTY,
                0,
                ThinSummaryKind::Vtable(ThinVtableFact {
                    concrete,
                    trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        trait_ref,
                    )),
                    methods,
                }),
            )));
            let mut it = mk_item(name, "user", name, Interns::default());
            it.kind = ItemKind::Vtable;
            it.jir = LinkJir::SummaryOnly {
                summary: Arc::new(summary),
                linked_interns: None,
            };
            it
        };

        let mk_decoded_vt =
            |name: &str, concrete: TypeId, trait_ref: DefinitionId, m0: &str, h: u64| {
                let mut ins = make_interns();
                let m_sym = ins.intern_str(m0);
                let ins_arc = Arc::new(ins);
                let body = Body::Vtable(VtableBody {
                    item: item_id(CORE_CRATE, h),
                    concrete,
                    trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                        trait_ref,
                    )),
                    drop_in_place: None,
                    size: 4,
                    align: std::num::NonZeroU64::new(4).unwrap(),
                    methods: vec![VtableMethod::Method(DirectItemRef {
                        item: item_id(CORE_CRATE, h + 100),
                        link_name: m_sym,
                    })],
                });
                let mut it = mk_item(name, "core", name, (*ins_arc).clone());
                it.kind = ItemKind::Vtable;
                it.jir = LinkJir::from_decoded(
                    crate::jir::summary::ItemSummary::synthetic_available(
                        JsName::from(name),
                        Some(body.item()),
                    )
                    .with_kind(ItemKind::Vtable),
                    body,
                    crate::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                    ins_arc,
                );
                it
            };

        let mk_check_fn = |h: u64, const_ty: TypeId| {
            let mut ins = make_interns();
            let s_eq = ins.intern_str("type_id_eq");
            let mut b =
                FuncBuilder::new(item_id(USER_CRATE, h), sig(vec![REF_DYN_ANY_TY], BOOL_TY));
            let p_fat = b.param(REF_DYN_ANY_TY, NO_ORIGIN);
            let v_tid = b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Virtual {
                        slot: 3,
                        receiver: DYN_ANY_TY,
                    },
                    args: vec![p_fat],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                TID_TY,
                NO_ORIGIN,
            );
            let v_c = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(type_id_const(const_ty)),
                TID_TY,
                NO_ORIGIN,
            );
            let v_eq = b.op(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_eq,
                    types: vec![],
                    fallback: None,
                    args: vec![v_tid, v_c],
                    track_caller: CallerLocation::None,
                },
                BOOL_TY,
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v_eq)));
            (ins, b.finish())
        };

        let mk_upcast_fn = |h: u64, from_ty: TypeId, to_ty: TypeId| {
            let ins = make_interns();
            let mut b = FuncBuilder::new(item_id(USER_CRATE, h), sig(vec![from_ty], to_ty));
            let p = b.param(from_ty, NO_ORIGIN);
            let up = b.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::DynUpcast { slot: None },
                    v: p,
                    from: from_ty,
                    to: to_ty,
                },
                to_ty,
                NO_ORIGIN,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(up)));
            (ins, b.finish())
        };

        let mut item_index = crate::lower::js::host::ItemIndex::new();
        item_index.insert(
            item_id(CORE_CRATE, 500),
            crate::lower::js::host::ItemEntry {
                name: "core_tid_eq".to_owned(),
                params: Some(2),
                result: Some(BOOL_TY),
                arguments: vec![TID_TY, TID_TY],
                caller_location: false,
                caller_location_def: None,
                is_core: true,
                is_zst_closure_receiver: false,
                standard: Some(StandardOperation::TypeIdEq),
            },
        );

        let has_vtable_eq = |f: &VerifiedFunc<mires_jir_ssa::repr::PreAbi>| {
            f.blocks
                .iter()
                .flat_map(|b| b.all_ops())
                .any(|op| matches!(op.kind, OpKind::VtableEq { .. }))
        };

        // Case 1: ThinLTO cross-partition live subtrait vtable `vt_sq_shape` sharing slot-0
        // `<Sq as Any>::type_id` (`sq_type_id`), with NO `DynUpcast` in the current partition:
        // `Sq` MUST fail closed while unrelated `Circle` STILL folds to `VtableEq`.
        {
            let mut table = BTreeMap::new();
            table.insert(
                JsName::from("vt_sq_any"),
                mk_thin_vt(
                    "vt_sq_any",
                    SQ_TY,
                    ANY_DEF,
                    vec![Some(JsName::from("sq_type_id"))],
                    1,
                ),
            );
            table.insert(
                JsName::from("vt_sq_shape"),
                mk_thin_vt(
                    "vt_sq_shape",
                    SQ_TY,
                    SHAPE_DEF,
                    vec![
                        Some(JsName::from("sq_type_id")),
                        Some(JsName::from("sq_area")),
                    ],
                    2,
                ),
            );
            table.insert(
                JsName::from("vt_circle_any"),
                mk_thin_vt(
                    "vt_circle_any",
                    CIRCLE_TY,
                    ANY_DEF,
                    vec![Some(JsName::from("circle_type_id"))],
                    3,
                ),
            );
            let mut funcs = BTreeMap::new();
            let mut scope = BTreeSet::new();
            for (name, ty, h) in [("check_sq", SQ_TY, 10), ("check_circle", CIRCLE_TY, 11)] {
                let (ins, func) = mk_check_fn(h, ty);
                table.insert(JsName::from(name), mk_item(name, "user", name, ins));
                let v = func
                    .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(
                        table[name].jir.interns().unwrap(),
                    )
                    .expect("verifies");
                funcs.insert(JsName::from(name), Ok(v));
                scope.insert(JsName::from(name));
            }
            let live_vts: BTreeSet<JsName> = ["vt_sq_any", "vt_sq_shape", "vt_circle_any"]
                .into_iter()
                .map(JsName::from)
                .collect();
            let mut part_interns = BTreeMap::new();
            let touched = fold_const_type_id_branches_with_interns(
                &table,
                &scope,
                &mut part_interns,
                &mut funcs,
                AnyVtableFoldConfig {
                    may_split_fstr_vtables: false,
                    live_vtables: Some(&live_vts),
                    items: Some(&item_index),
                },
            );
            assert!(
                !touched.contains("check_sq") && touched.contains("check_circle"),
                "only check_circle should be touched, got {touched:?}"
            );
            assert!(
                !has_vtable_eq(funcs["check_sq"].as_ref().unwrap()),
                "Sq with live primary-supertrait Shape vtable MUST NOT fold to VtableEq"
            );
            assert!(
                has_vtable_eq(funcs["check_circle"].as_ref().unwrap()),
                "unrelated Circle without subtrait vtable MUST still fold to VtableEq"
            );
        }

        // Case 2: Direct `&dyn Shape -> &dyn Any` and `Box<dyn Shape> -> Box<dyn Any>` upcasts
        // MUST fail closed even if no subtrait vtable is in `table`.
        for (label, from_ty, to_ty) in [
            ("ref_shape_upcast", REF_DYN_SHAPE_TY, REF_DYN_ANY_TY),
            ("box_shape_upcast", BOX_DYN_SHAPE_TY, BOX_DYN_ANY_TY),
        ] {
            let mut table = BTreeMap::new();
            table.insert(
                JsName::from("vt_sq_any"),
                mk_decoded_vt("vt_sq_any", SQ_TY, ANY_DEF, "sq_type_id", 20),
            );
            let (c_ins, c_func) = mk_check_fn(21, SQ_TY);
            let (u_ins, u_func) = mk_upcast_fn(22, from_ty, to_ty);
            table.insert(
                JsName::from("check_sq"),
                mk_item("check_sq", "user", "check_sq", c_ins),
            );
            table.insert(
                JsName::from("upcast"),
                mk_item("upcast", "user", "upcast", u_ins),
            );
            let mut funcs = BTreeMap::new();
            funcs.insert(
                JsName::from("check_sq"),
                Ok(c_func
                    .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(
                        table["check_sq"].jir.interns().unwrap(),
                    )
                    .expect("verifies")),
            );
            funcs.insert(
                JsName::from("upcast"),
                Ok(u_func
                    .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(
                        table["upcast"].jir.interns().unwrap(),
                    )
                    .expect("verifies")),
            );
            let live: BTreeSet<JsName> = table.keys().cloned().collect();
            let mut part_interns = BTreeMap::new();
            let touched = fold_const_type_id_branches_with_interns(
                &table,
                &live,
                &mut part_interns,
                &mut funcs,
                AnyVtableFoldConfig {
                    may_split_fstr_vtables: false,
                    live_vtables: None,
                    items: Some(&item_index),
                },
            );
            assert!(
                !touched.contains("check_sq")
                    && !has_vtable_eq(funcs["check_sq"].as_ref().unwrap()),
                "{label} MUST disqualify VtableEq folding"
            );
        }

        // Case 3: Pure auto-trait strip `&(dyn Any + Send) -> &dyn Any` shares the exact same
        // `Any` vtable principal and MUST still fold to `VtableEq`.
        {
            let mut table = BTreeMap::new();
            table.insert(
                JsName::from("vt_sq_any"),
                mk_decoded_vt("vt_sq_any", SQ_TY, ANY_DEF, "sq_type_id", 30),
            );
            let (c_ins, c_func) = mk_check_fn(31, SQ_TY);
            let (u_ins, u_func) = mk_upcast_fn(32, REF_DYN_ANY_SEND_TY, REF_DYN_ANY_TY);
            table.insert(
                JsName::from("check_sq"),
                mk_item("check_sq", "user", "check_sq", c_ins),
            );
            table.insert(
                JsName::from("upcast_send"),
                mk_item("upcast_send", "user", "upcast_send", u_ins),
            );
            let mut funcs = BTreeMap::new();
            funcs.insert(
                JsName::from("check_sq"),
                Ok(c_func
                    .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(
                        table["check_sq"].jir.interns().unwrap(),
                    )
                    .expect("verifies")),
            );
            funcs.insert(
                JsName::from("upcast_send"),
                Ok(u_func
                    .into_verified_with_interns::<mires_jir_ssa::repr::PreAbi>(
                        table["upcast_send"].jir.interns().unwrap(),
                    )
                    .expect("verifies")),
            );
            let live: BTreeSet<JsName> = table.keys().cloned().collect();
            let mut part_interns = BTreeMap::new();
            let touched = fold_const_type_id_branches_with_interns(
                &table,
                &live,
                &mut part_interns,
                &mut funcs,
                AnyVtableFoldConfig {
                    may_split_fstr_vtables: false,
                    live_vtables: None,
                    items: Some(&item_index),
                },
            );
            assert!(
                touched.contains("check_sq") && has_vtable_eq(funcs["check_sq"].as_ref().unwrap()),
                "auto-trait strip `&(dyn Any + Send) -> &dyn Any` MUST preserve VtableEq folding"
            );
        }
    }
}
