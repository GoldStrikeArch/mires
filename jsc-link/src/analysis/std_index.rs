//! Standard-library crate discovery (`core`/`alloc`/`std` `StableCrateId`s) and shared
//! [`ConstTree`] reference walkers.
//!
//! Centralizes two pieces of whole-program metadata previously duplicated across `analysis/` and
//! `link/facades.rs`:
//!
//! * [`StdCrateIndex`]: computes unforgeable `core`, `alloc`, and `std` `DefinitionId::crate_id`
//!   sets once from a program's link table or JIR-R functions.
//! * [`visit_const_tree`], [`visit_const_tree_refs`], and [`visit_const_fn_names`]: single
//!   exhaustive recursive traversal over [`ConstTree`] constants with short-circuiting
//!   [`ControlFlow`].

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ops::ControlFlow;

use mires_jir_ssa::repr::{Func, OpKind};
use rcgjs_object::jir::interns::{Interns, StrId};
use rcgjs_object::jir::semantic::{
    BodySemantic, CallSemantic, Callee, ConstTree, GlobalReference, StandardOperation, Terminator,
};
use rcgjs_object::jir::types::{RepresentationCandidate, TypeId, TypeKind, TypeTable};

use crate::item::{JsName, LinkItem};

/// Canonical `StableCrateId` (`DefinitionId::crate_id`) sets discovered for Rust's standard
/// library crates (`core`, `alloc`, `std`).
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct StdCrateIndex {
    /// Authenticated `core` crate IDs derived exclusively from rustc-tagged `core` standard
    /// operations ([`is_core_std_op`]). Cannot be spoofed via `--crate-name core`.
    pub auth_core: BTreeSet<u64>,
    /// Authenticated `core` crate IDs derived specifically from `StandardOperation::StrIndex`
    /// call sites (used to authenticate `core::str::slice_error_fail`).
    pub str_index_core: BTreeSet<u64>,
    /// Fallback `core` crate IDs identified by `crate_name == "core"` and `"core"` origin metadata.
    pub named_core: BTreeSet<u64>,
    /// Unforgeable `core` and `alloc` crate IDs (from `core`/`alloc` items, `CallSemantic::Standard`
    /// callees, and rustc-tagged `Vec`/`Box`/`String` ADT wrappers).
    pub core_and_alloc: BTreeSet<u64>,
    /// `std` crate IDs (`crate_name == "std"`).
    #[allow(
        dead_code,
        reason = "shared std crate ID set for analyses querying std-crate items"
    )]
    pub std: BTreeSet<u64>,
}

/// Whether `op` is a rustc-tagged [`StandardOperation`] owned by `core` (never `alloc`/`std`).
pub fn is_core_std_op(op: StandardOperation) -> bool {
    op.is_str()
        || op.is_fast_str_op()
        || matches!(
            op,
            StandardOperation::SliceSwap
                | StandardOperation::SliceSort
                | StandardOperation::SliceSortCmp
                | StandardOperation::F64FromStr
                | StandardOperation::F32FromStr
                | StandardOperation::FormatArgumentNewDisplay
                | StandardOperation::FormatArgsNew
        )
}

impl StdCrateIndex {
    /// Discovers standard-library crate IDs across a program's JIR-S [`LinkItem`] table in one
    /// pass (scanning each unique shared [`Interns`] / [`TypeTable`] at most once).
    pub fn discover(table: &BTreeMap<JsName, LinkItem>) -> Self {
        let mut idx = Self::default();
        let mut seen_interns: HashSet<usize> = HashSet::new();

        for item in table.values() {
            let Some(body) = item.jir.body.as_ref() else {
                continue;
            };
            let crate_id = body.item.definition.crate_id;

            if item.crate_name == "core" || item.crate_name == "alloc" {
                idx.core_and_alloc.insert(crate_id);
            } else if item.crate_name == "std" {
                idx.std.insert(crate_id);
            }

            if matches!(body.semantic, BodySemantic::Standard(op) if is_core_std_op(op)) {
                idx.auth_core.insert(crate_id);
            }

            for block in body.function_blocks() {
                if let Terminator::Call(call) = &block.terminator {
                    if let CallSemantic::Standard(op) = call.semantic {
                        if let Callee::Direct {
                            item: callee_item, ..
                        } = &call.callee
                        {
                            let cid = callee_item.definition.crate_id;
                            idx.core_and_alloc.insert(cid);
                            if is_core_std_op(op) {
                                idx.auth_core.insert(cid);
                            }
                            if op == StandardOperation::StrIndex {
                                idx.str_index_core.insert(cid);
                            }
                        }
                    }
                }
            }

            let Some(interns) = item.jir.interns() else {
                continue;
            };
            if item.crate_name == "core" {
                let (origin_crate, _) = crate::lower::semantic_ops::item_origin_info(item, interns);
                if origin_crate == "core" {
                    idx.named_core.insert(crate_id);
                }
            }

            // Items from the same crate/CGU share a single `Arc<Interns>` / `TypeTable`.
            if seen_interns.insert(std::ptr::from_ref(interns) as usize) {
                harvest_stdlib_adt_crates(interns, &mut idx.core_and_alloc);
            }
        }

        idx
    }

    /// Discovers standard-library crate IDs from a set of lowered JIR-R [`Func`]s alongside their
    /// [`LinkItem`] metadata and interns resolver.
    pub fn discover_from_funcs<'a, F>(
        funcs: impl IntoIterator<Item = (&'a JsName, &'a Func)>,
        table: &BTreeMap<JsName, LinkItem>,
        get_interns: F,
    ) -> Self
    where
        F: Fn(&JsName) -> Option<&'a Interns>,
    {
        let mut idx = Self::default();
        for (name, func) in funcs {
            let crate_id = func.item.definition.crate_id;
            if let Some(item) = table.get(name) {
                if item.crate_name == "core" || item.crate_name == "alloc" {
                    idx.core_and_alloc.insert(crate_id);
                } else if item.crate_name == "std" {
                    idx.std.insert(crate_id);
                }
                if matches!(
                    item.jir.body.as_ref().map(|b| b.semantic),
                    Some(BodySemantic::Standard(op)) if is_core_std_op(op)
                ) {
                    idx.auth_core.insert(crate_id);
                }
                if item.crate_name == "core" {
                    if let Some(interns) = get_interns(name) {
                        let (origin_crate, _) =
                            crate::lower::semantic_ops::item_origin_info(item, interns);
                        if origin_crate == "core" {
                            idx.named_core.insert(crate_id);
                        }
                    }
                }
            }

            for block in &func.blocks {
                for op in block.all_ops() {
                    if let OpKind::Call {
                        callee: Callee::Direct { item, .. },
                        function: None,
                        semantic: CallSemantic::Standard(std_op),
                        host: None,
                        ..
                    } = &op.kind
                    {
                        let cid = item.definition.crate_id;
                        idx.core_and_alloc.insert(cid);
                        if is_core_std_op(*std_op) {
                            idx.auth_core.insert(cid);
                        }
                        if *std_op == StandardOperation::StrIndex {
                            idx.str_index_core.insert(cid);
                        }
                    }
                }
            }
        }
        idx
    }

    /// Returns authenticated `core` crate IDs when any rustc-tagged `core` operation is present,
    /// falling back to `named_core` otherwise.
    pub fn core_crate_ids(&self) -> &BTreeSet<u64> {
        if !self.auth_core.is_empty() {
            &self.auth_core
        } else {
            &self.named_core
        }
    }

    /// Unique `core` crate ID from [`Self::core_crate_ids`], or `None` if zero or ambiguous.
    pub fn unique_core_crate(&self) -> Option<u64> {
        let ids = self.core_crate_ids();
        (ids.len() == 1)
            .then(|| ids.iter().next().copied())
            .flatten()
    }

    /// Unique `core` crate ID authenticated by `StandardOperation::StrIndex` callees
    /// (never falls back to `named_core`).
    pub fn unique_str_index_core_crate(&self) -> Option<u64> {
        (self.str_index_core.len() == 1)
            .then(|| self.str_index_core.iter().next().copied())
            .flatten()
    }
}

/// Harvests `alloc` and `core` crate IDs from rustc-tagged `Vec`/`Box`/`String` ADTs and their
/// internal wrapper fields (`RawVec`, `RawVecInner`, `Unique`, `NonNull`, `PhantomData`).
fn harvest_stdlib_adt_crates(interns: &Interns, out: &mut BTreeSet<u64>) {
    let mut work = Vec::new();
    for desc in interns.types.descriptors() {
        if matches!(
            desc.meta.candidate,
            RepresentationCandidate::Vec
                | RepresentationCandidate::Box
                | RepresentationCandidate::String
        ) {
            work.push(desc.id);
        }
    }
    let mut seen = BTreeSet::new();
    while let Some(ty_id) = work.pop() {
        let ty_id = interns.types.peeled(ty_id);
        if !seen.insert(ty_id) {
            continue;
        }
        let Some(desc) = interns.types.get(ty_id) else {
            continue;
        };
        let TypeKind::Adt { def, variants, .. } = &desc.kind else {
            continue;
        };
        out.insert(def.crate_id);
        if variants.len() == 1 {
            for field in &variants[0].fields {
                let fty = interns.types.peeled(field.ty);
                if matches!(
                    adt_short_name(&interns.types, interns, fty),
                    "RawVec" | "RawVecInner" | "Unique" | "NonNull" | "PhantomData"
                ) {
                    work.push(fty);
                }
            }
        }
    }
}

pub(crate) fn adt_short_name<'a>(
    table: &'a TypeTable,
    interns: &'a Interns,
    ty: TypeId,
) -> &'a str {
    let Some(desc) = table.get(ty) else {
        return "";
    };
    if let TypeKind::Adt { variants, .. } = &desc.kind {
        if variants.len() == 1 {
            return interns.str(variants[0].name).unwrap_or("");
        }
    }
    ""
}

/// Reference encountered while recursively walking a [`ConstTree`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConstTreeRef<'a> {
    /// `ConstTree::Global { target, .. }`
    Global(&'a GlobalReference),
    /// `ConstTree::StaticField { target, .. }` or `ConstTree::StaticSlice { target, .. }`
    StaticAccess(&'a GlobalReference),
    /// Vtable symbol referenced by `ConstTree::Dyn { vtable, .. }`.
    Vtable(StrId),
}

/// Visits every node in `tree` in pre-order, short-circuiting on `ControlFlow::Break`.
pub fn visit_const_tree<'a, B>(
    tree: &'a ConstTree,
    visit: &mut impl FnMut(&'a ConstTree) -> ControlFlow<B>,
) -> ControlFlow<B> {
    visit(tree)?;
    match tree {
        ConstTree::Aggregate(items) | ConstTree::Slice(items) => {
            for item in items {
                visit_const_tree(item, visit)?;
            }
        }
        ConstTree::Variant { fields, .. } => {
            for field in fields {
                visit_const_tree(field, visit)?;
            }
        }
        ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
            visit_const_tree(inner, visit)?;
        }
        ConstTree::Unit
        | ConstTree::Scalar { .. }
        | ConstTree::Str(_)
        | ConstTree::Global { .. }
        | ConstTree::Address(_)
        | ConstTree::SliceAddress { .. }
        | ConstTree::StaticField { .. }
        | ConstTree::StaticSlice { .. } => {}
    }
    ControlFlow::Continue(())
}

/// Visits every global, static, and vtable reference inside `tree` at any depth, short-circuiting
/// on `ControlFlow::Break`.
pub fn visit_const_tree_refs<'a, B>(
    tree: &'a ConstTree,
    visit: &mut impl FnMut(ConstTreeRef<'a>) -> ControlFlow<B>,
) -> ControlFlow<B> {
    visit_const_tree(tree, &mut |node| match node {
        ConstTree::Global { target, .. } => visit(ConstTreeRef::Global(target)),
        ConstTree::StaticField { target, .. } | ConstTree::StaticSlice { target, .. } => {
            visit(ConstTreeRef::StaticAccess(target))
        }
        ConstTree::Dyn { vtable, .. } => visit(ConstTreeRef::Vtable(*vtable)),
        _ => ControlFlow::Continue(()),
    })
}

/// Visits the resolved link name of every `GlobalReference::Function` inside `tree` at any depth.
pub fn visit_const_fn_names<'a>(
    tree: &ConstTree,
    interns: &'a Interns,
    visit: &mut impl FnMut(&'a str),
) {
    let _ = visit_const_tree_refs(tree, &mut |r| {
        if let ConstTreeRef::Global(GlobalReference::Function { link_name, .. }) = r {
            if let Some(name) = interns.str(*link_name) {
                visit(name);
            }
        }
        ControlFlow::<()>::Continue(())
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use rcgjs_object::jir::semantic::{DefinitionId, ItemId};

    fn dummy_item(hash: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            instantiation: 0,
        }
    }

    #[test]
    fn visit_const_tree_refs_collects_nested_globals_statics_and_vtables() {
        let mut interns = Interns::new();
        let fn_name = interns.intern_str("my_fn");
        let stat_name = interns.intern_str("my_static");
        let vtable_name = interns.intern_str("vtable$T");

        let tree = ConstTree::Aggregate(vec![
            ConstTree::Reference(Box::new(ConstTree::Global {
                target: GlobalReference::Function {
                    item: dummy_item(1),
                    link_name: fn_name,
                },
                offset: 0,
            })),
            ConstTree::Variant {
                variant: 0,
                fields: vec![ConstTree::Dyn {
                    data: Box::new(ConstTree::StaticSlice {
                        target: GlobalReference::Static {
                            definition: dummy_item(2).definition,
                            link_name: stat_name,
                        },
                        path: Vec::new(),
                        start: 0,
                        length: 4,
                    }),
                    concrete: TypeId(1),
                    vtable: vtable_name,
                }],
            },
        ]);

        let mut fn_names = Vec::new();
        visit_const_fn_names(&tree, &interns, &mut |n| fn_names.push(n));
        assert_eq!(fn_names, vec!["my_fn"]);

        let mut refs = Vec::new();
        let _ = visit_const_tree_refs(&tree, &mut |r| {
            refs.push(match r {
                ConstTreeRef::Global(GlobalReference::Function { link_name, .. }) => {
                    format!("fn:{}", interns.str(*link_name).unwrap())
                }
                ConstTreeRef::StaticAccess(GlobalReference::Static { link_name, .. }) => {
                    format!("static:{}", interns.str(*link_name).unwrap())
                }
                ConstTreeRef::Vtable(vt) => format!("vtable:{}", interns.str(vt).unwrap()),
                _ => "other".to_owned(),
            });
            ControlFlow::<()>::Continue(())
        });
        assert_eq!(
            refs,
            vec!["fn:my_fn", "vtable:vtable$T", "static:my_static"]
        );
    }

    #[test]
    fn visit_const_tree_refs_short_circuits_on_break() {
        let mut interns = Interns::new();
        let fn1 = interns.intern_str("f1");
        let fn2 = interns.intern_str("f2");
        let tree = ConstTree::Slice(vec![
            ConstTree::Global {
                target: GlobalReference::Function {
                    item: dummy_item(1),
                    link_name: fn1,
                },
                offset: 0,
            },
            ConstTree::Global {
                target: GlobalReference::Function {
                    item: dummy_item(2),
                    link_name: fn2,
                },
                offset: 0,
            },
        ]);

        let mut visited = 0usize;
        let result = visit_const_tree_refs(&tree, &mut |_| {
            visited += 1;
            ControlFlow::Break(())
        });
        assert!(result.is_break());
        assert_eq!(visited, 1);
    }

    #[test]
    fn std_crate_index_authenticates_core_and_rejects_spoof_when_auth_present() {
        use crate::item::{
            AllocatorProvider, ItemKind, ItemMap, LinkJir, Linkage, OptimizationInfo,
        };
        use crate::jir::origin::{CallerLocation, OriginId, OriginTable};
        use crate::jir::repr::{FuncBuilder, RTerm};
        use crate::jir::semantic::{AbiSignature, Signature};

        const CORE_ID: u64 = 100;
        const SPOOF_ID: u64 = 200;
        const ALLOC_ID: u64 = 300;
        const STD_ID: u64 = 400;
        const U32: TypeId = TypeId(1);
        const O: OriginId = OriginId(0);

        let mut interns = Interns::new();
        let core_path = interns.intern_str("core::str::len");
        let helper_link = interns.intern_str("core$str$len");

        let make_func = |crate_id: u64, hash: u64, call_core: bool| {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    abi: AbiSignature::default(),
                    arguments: Vec::new(),
                    result: U32,
                },
            );
            if call_core {
                b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: Callee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: CORE_ID,
                                    local_hash: 99,
                                },
                                instantiation: 0,
                            },
                            link_name: helper_link,
                        },
                        function: None,
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::StrIndex),
                        host: None,
                    },
                    U32,
                    O,
                );
            }
            let z = b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 4 }),
                U32,
                O,
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(z)));
            b.finish()
        };

        let make_item = |name: &str, crate_name: &str, path: StrId| {
            let mut jir = LinkJir::default();
            jir.origins = Some(OriginTable {
                origins: Vec::new(),
                statements: Vec::new(),
                terminators: Vec::new(),
                locals: Vec::new(),
                item_path: path,
                root: None,
            });
            LinkItem {
                name: JsName::new(name.to_owned()),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: name.to_owned(),
                crate_name: crate_name.to_owned(),
                order: None,
                map: ItemMap::default(),
                dts: None,
                optimization: OptimizationInfo::default(),
                allocator_provider: AllocatorProvider::Unknown,
                jir,
            }
        };

        let n_spoof = JsName::new("spoof_core".to_owned());
        let n_alloc = JsName::new("alloc_fn".to_owned());
        let n_std = JsName::new("std_fn".to_owned());
        let n_caller = JsName::new("user_caller".to_owned());

        let mut table = BTreeMap::new();
        table.insert(n_spoof.clone(), make_item("spoof_core", "core", core_path));
        table.insert(n_alloc.clone(), make_item("alloc_fn", "alloc", core_path));
        table.insert(n_std.clone(), make_item("std_fn", "std", core_path));
        table.insert(
            n_caller.clone(),
            make_item("user_caller", "user", core_path),
        );

        let f_spoof = make_func(SPOOF_ID, 1, false);
        let f_alloc = make_func(ALLOC_ID, 2, false);
        let f_std = make_func(STD_ID, 3, false);
        let f_caller_no_core = make_func(500, 4, false);
        let f_caller_with_core = make_func(500, 4, true);

        // Without any authenticated core std op: `unique_str_index_core_crate` rejects spoof.
        let idx_unauth = StdCrateIndex::discover_from_funcs(
            [
                (&n_spoof, &f_spoof),
                (&n_alloc, &f_alloc),
                (&n_std, &f_std),
                (&n_caller, &f_caller_no_core),
            ],
            &table,
            |_| Some(&interns),
        );
        assert_eq!(idx_unauth.unique_str_index_core_crate(), None);
        assert_eq!(idx_unauth.unique_core_crate(), Some(SPOOF_ID));
        assert!(idx_unauth.std.contains(&STD_ID));
        assert!(idx_unauth.core_and_alloc.contains(&ALLOC_ID));

        // With an authenticated core std op: authentic `CORE_ID` wins over `--crate-name core` spoof.
        let idx_auth = StdCrateIndex::discover_from_funcs(
            [
                (&n_spoof, &f_spoof),
                (&n_alloc, &f_alloc),
                (&n_std, &f_std),
                (&n_caller, &f_caller_with_core),
            ],
            &table,
            |_| Some(&interns),
        );
        assert_eq!(idx_auth.unique_str_index_core_crate(), Some(CORE_ID));
        assert_eq!(idx_auth.unique_core_crate(), Some(CORE_ID));
    }
}
