//! Closed-world `dyn core::fmt::Write::write_fmt` CHA and zero-placeholder literal bypass.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::jir::interns::Interns;
use crate::jir::origin::{CallerLocation, OriginId};
use crate::jir::repr::{
    CallLikeThrowingOpKind, Carrier, Func, Op, OpKind, RBlockId, RCallee, Root, ValueDef, ValueId,
};
use crate::jir::semantic::{
    Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, StandardOperation,
    VtableBody, VtableMethod,
};
use crate::jir::types::{AdtKind, RepresentationCandidate, TypeId, TypeKind, TypeTable};

use super::analyze::use_counts;
use super::template::{
    decode_const_from_str_arguments, decode_const_single_literal_template,
    decode_from_str_template, decode_odd_from_str_len, decode_single_literal_template_inner,
    is_arguments_struct_ty,
};
use super::view::{is_borrow_or_reborrow, View};
use super::write_ok_expr;

pub(super) struct FmtWriteCha {
    trait_def: DefinitionId,
    pub(super) write_str_slot: u32,
    pub(super) write_fmt_slot: u32,
    core_crate_ids: BTreeSet<u64>,
}

struct VtableInfo<'a> {
    concrete: TypeId,
    trait_ref: Option<DefinitionId>,
    methods: Vec<Option<JsName>>,
    interns: Option<&'a Interns>,
    has_trait_vptr: bool,
}

fn collect_core_crate_ids(
    table: &BTreeMap<JsName, LinkItem>,
    items: &crate::lower::js::host::ItemIndex,
) -> BTreeSet<u64> {
    let mut ids = BTreeSet::new();
    for (id, entry) in items {
        if entry.is_core {
            ids.insert(id.definition.crate_id);
        }
    }
    for item in table.values() {
        if item.crate_name == "core" {
            if let Some(id) = item.jir.summary().and_then(|s| s.key.item) {
                ids.insert(id.definition.crate_id);
            }
        }
    }
    ids
}

fn is_authenticated_core_item(
    link_item: &LinkItem,
    items: &crate::lower::js::host::ItemIndex,
    core_crate_ids: &BTreeSet<u64>,
) -> bool {
    if let Some(id) = link_item.jir.summary().and_then(|s| s.key.item) {
        if let Some(entry) = items.get(&id) {
            return entry.is_core;
        }
        if core_crate_ids.contains(&id.definition.crate_id) {
            return true;
        }
    }
    link_item.crate_name == "core"
}

fn is_fmt_write_str_item(
    method_item: &LinkItem,
    items: &crate::lower::js::host::ItemIndex,
    core_crate_ids: &BTreeSet<u64>,
) -> bool {
    if method_item
        .jir
        .summary()
        .and_then(|s| s.key.item)
        .and_then(|id| items.get(&id))
        .and_then(|e| e.standard)
        == Some(StandardOperation::StringFmtWriteStr)
    {
        return true;
    }
    let path = method_item.debug_path.as_str();
    path.ends_with("as core::fmt::Write>::write_str")
        || path.ends_with("as std::fmt::Write>::write_str")
        || (is_authenticated_core_item(method_item, items, core_crate_ids)
            && path.ends_with("as fmt::Write>::write_str"))
}

fn is_any_fmt_write_fmt_item(
    method_item: &LinkItem,
    items: &crate::lower::js::host::ItemIndex,
    core_crate_ids: &BTreeSet<u64>,
) -> bool {
    if method_item
        .jir
        .summary()
        .and_then(|s| s.key.item)
        .and_then(|id| items.get(&id))
        .and_then(|e| e.standard)
        == Some(StandardOperation::StringFmtWriteFmt)
    {
        return true;
    }
    let path = method_item.debug_path.as_str();
    matches!(
        path,
        "core::fmt::Write::write_fmt" | "std::fmt::Write::write_fmt"
    ) || path.ends_with("as core::fmt::Write>::write_fmt")
        || path.ends_with("as std::fmt::Write>::write_fmt")
        || (is_authenticated_core_item(method_item, items, core_crate_ids)
            && (path == "fmt::Write::write_fmt" || path.ends_with("as fmt::Write>::write_fmt")))
}

fn is_default_fmt_write_fmt_item(
    method_item: &LinkItem,
    vtable: &VtableInfo<'_>,
    trait_def: DefinitionId,
    items: &crate::lower::js::host::ItemIndex,
    core_crate_ids: &BTreeSet<u64>,
) -> bool {
    if !is_authenticated_core_item(method_item, items, core_crate_ids) {
        return false;
    }
    match method_item.debug_path.as_str() {
        "core::fmt::Write::write_fmt"
        | "std::fmt::Write::write_fmt"
        | "fmt::Write::write_fmt"
        | "<core::fmt::Formatter<'_> as core::fmt::Write>::write_fmt"
        | "<std::fmt::Formatter<'_> as std::fmt::Write>::write_fmt"
        | "<fmt::Formatter<'_> as fmt::Write>::write_fmt"
        | "<core::fmt::Formatter as core::fmt::Write>::write_fmt"
        | "<std::fmt::Formatter as std::fmt::Write>::write_fmt"
        | "<fmt::Formatter as fmt::Write>::write_fmt" => true,
        // `<&mut W as Write>::write_fmt` delegates to `(*self).write_fmt(args)`: safe only when
        // `W` is `dyn fmt::Write` (coinductively covered by the closed world) or `String`
        // (standard default `write_fmt`); fail closed for arbitrary `&mut CustomWriter`.
        "<&mut W as core::fmt::Write>::write_fmt"
        | "<&mut W as std::fmt::Write>::write_fmt"
        | "<&mut W as fmt::Write>::write_fmt" => {
            let Some(vt_interns) = vtable.interns else {
                return false;
            };
            let types = &vt_interns.types;
            let Some(TypeKind::Reference {
                mutable: true,
                pointee,
            }) = types.get(types.peeled(vtable.concrete)).map(|d| &d.kind)
            else {
                return false;
            };
            let Some(inner) = types.get(types.peeled(*pointee)) else {
                return false;
            };
            inner.candidate() == RepresentationCandidate::String
                || matches!(
                    inner.kind,
                    TypeKind::Dynamic {
                        principal: Some(p),
                        ..
                    } if p.def == trait_def
                )
        }
        _ => false,
    }
}

fn extract_vtable_info<'a>(
    link_item: &'a LinkItem,
    table: &BTreeMap<JsName, LinkItem>,
) -> Option<VtableInfo<'a>> {
    if let Some(vt) = link_item.jir.body().and_then(Body::as_vtable) {
        let vt_interns = link_item.jir.interns()?;
        let mut methods = Vec::with_capacity(vt.methods.len());
        let mut has_trait_vptr = false;
        for entry in &vt.methods {
            match entry {
                VtableMethod::Method(direct) => {
                    let sym = vt_interns.str(direct.link_name)?;
                    methods.push(Some(JsName::new(sym.to_owned())));
                }
                VtableMethod::Vacant => methods.push(None),
                VtableMethod::TraitVPtr(sym_id) => {
                    let sym = vt_interns.str(*sym_id)?;
                    if !table.contains_key(sym) {
                        return None;
                    }
                    has_trait_vptr = true;
                    methods.push(None);
                }
            }
        }
        return Some(VtableInfo {
            concrete: vt.concrete,
            trait_ref: vt.trait_def(),
            methods,
            interns: Some(vt_interns),
            has_trait_vptr,
        });
    }
    let fact = link_item
        .jir
        .summary()
        .and_then(|s| s.thin())
        .filter(|t| t.is_current_format())
        .and_then(|t| t.as_vtable())?;
    Some(VtableInfo {
        concrete: fact.concrete,
        trait_ref: fact.trait_def(),
        methods: fact.methods.clone(),
        interns: link_item.jir.interns(),
        has_trait_vptr: false,
    })
}

fn type_mentions_dyn_trait(types: &TypeTable, roots: &[TypeId], trait_def: DefinitionId) -> bool {
    let mut visited = BTreeSet::new();
    let mut stack = Vec::new();
    for &root in roots {
        if visited.insert(root) {
            stack.push(root);
        }
    }
    while let Some(ty) = stack.pop() {
        let Some(desc) = types.get(ty) else {
            return true;
        };
        let mut push = |child: TypeId| {
            if visited.insert(child) {
                stack.push(child);
            }
        };
        match &desc.kind {
            TypeKind::Dynamic {
                principal: Some(p), ..
            } if p.def == trait_def => return true,
            TypeKind::Tuple(elems) => {
                for &elem in elems {
                    push(elem);
                }
            }
            TypeKind::Array { element, .. }
            | TypeKind::Slice(element)
            | TypeKind::Pattern(element)
            | TypeKind::Reference {
                pointee: element, ..
            }
            | TypeKind::RawPointer {
                pointee: element, ..
            } => push(*element),
            TypeKind::Adt { kind, .. } => match kind {
                AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                    for f in fields {
                        push(f.ty);
                    }
                }
                AdtKind::Enum { variants, .. } => {
                    for v in variants {
                        for f in &v.fields {
                            push(f.ty);
                        }
                    }
                }
                AdtKind::Opaque => {}
            },
            TypeKind::Closure { upvars, .. } | TypeKind::CoroutineClosure { upvars, .. } => {
                for &u in upvars {
                    push(u);
                }
            }
            TypeKind::Coroutine(coro) => {
                for saved in &coro.saved_locals {
                    push(saved.ty);
                }
                for &u in &coro.upvars {
                    push(u);
                }
            }
            _ => {}
        }
    }
    false
}

fn verify_fmt_write_vtable_slots(
    vtable: &VtableInfo<'_>,
    trait_def: DefinitionId,
    table: &BTreeMap<JsName, LinkItem>,
    items: &crate::lower::js::host::ItemIndex,
    core_crate_ids: &BTreeSet<u64>,
) -> Option<(u32, u32)> {
    if vtable.has_trait_vptr {
        return None;
    }
    let mut write_str_slot = None;
    let mut write_fmt_slot = None;
    for (idx, method_opt) in vtable.methods.iter().enumerate() {
        let Some(method_name) = method_opt else {
            continue;
        };
        let method_item = table.get(method_name)?;
        let abs_slot = VtableBody::HEADER_SLOTS.checked_add(u32::try_from(idx).ok()?)?;
        if is_fmt_write_str_item(method_item, items, core_crate_ids)
            && write_str_slot.replace(abs_slot).is_some()
        {
            return None;
        }
        if is_any_fmt_write_fmt_item(method_item, items, core_crate_ids)
            && (!is_default_fmt_write_fmt_item(
                method_item,
                vtable,
                trait_def,
                items,
                core_crate_ids,
            ) || write_fmt_slot.replace(abs_slot).is_some())
        {
            return None;
        }
    }
    let (ws, wf) = (write_str_slot?, write_fmt_slot?);
    (ws != wf).then_some((ws, wf))
}

fn boundary_exposes_dyn_trait(table: &BTreeMap<JsName, LinkItem>, trait_def: DefinitionId) -> bool {
    for link_item in table.values() {
        let is_export = link_item
            .jir
            .semantic()
            .is_some_and(BodySemantic::is_js_export);
        if !is_export && link_item.kind != ItemKind::Import {
            continue;
        }
        if let Some(thin) = link_item
            .jir
            .summary()
            .and_then(|s| s.thin())
            .filter(|t| t.is_current_format())
        {
            if thin.dyn_disqualified_traits().contains(&trait_def) {
                return true;
            }
        } else if let Some(Body::Function(fn_body)) = link_item.jir.body() {
            let Some(ins) = link_item.jir.interns() else {
                return true;
            };
            if type_mentions_dyn_trait(&ins.types, &fn_body.signature.arguments, trait_def)
                || type_mentions_dyn_trait(&ins.types, &[fn_body.signature.result], trait_def)
            {
                return true;
            }
        } else if is_export {
            return true;
        }
    }
    false
}

/// Closed-world CHA proving that every linked `core::fmt::Write` vtable resolves its `write_fmt`
/// slot to the standard default `core::fmt::Write::write_fmt` (or an authenticated core delegator
/// over `&mut dyn fmt::Write`/`&mut String`/`Formatter`), and agreeing on uniform
/// `(write_str_slot, write_fmt_slot)`. Fails closed (`None`) on any custom override, incomplete
/// vtable, declined function, or JS-boundary `dyn fmt::Write` exposure.
pub(super) fn analyze_fmt_write_cha<S>(
    table: &BTreeMap<JsName, LinkItem>,
    funcs: &BTreeMap<JsName, Result<crate::jir::repr::VerifiedFunc<S>, Decline>>,
    items: &crate::lower::js::host::ItemIndex,
) -> Option<FmtWriteCha> {
    if funcs.values().any(Result::is_err) {
        return None;
    }
    let core_crate_ids = collect_core_crate_ids(table, items);
    let mut all_vtables = Vec::new();
    let mut candidate_defs = BTreeSet::new();
    for link_item in table.values() {
        if link_item.kind != ItemKind::Vtable {
            continue;
        }
        let info = extract_vtable_info(link_item, table)?;
        if info.trait_ref.is_none() && !info.methods.is_empty() {
            return None;
        }
        if let Some(def_id) = info.trait_ref {
            for method_name in info.methods.iter().flatten() {
                if let Some(method_item) = table.get(method_name) {
                    let core_fmt_method =
                        is_authenticated_core_item(method_item, items, &core_crate_ids)
                            && (is_any_fmt_write_fmt_item(method_item, items, &core_crate_ids)
                                || is_fmt_write_str_item(method_item, items, &core_crate_ids));
                    if core_fmt_method {
                        candidate_defs.insert(def_id);
                    }
                }
            }
        }
        all_vtables.push(info);
    }
    if candidate_defs.len() != 1 {
        return None;
    }
    let trait_def = *candidate_defs.iter().next()?;
    let mut agreed_slots: Option<(u32, u32)> = None;
    for vtable in &all_vtables {
        if vtable.trait_ref != Some(trait_def) {
            continue;
        }
        let slots =
            verify_fmt_write_vtable_slots(vtable, trait_def, table, items, &core_crate_ids)?;
        match agreed_slots {
            None => agreed_slots = Some(slots),
            Some(prev) if prev != slots => return None,
            Some(_) => {}
        }
    }
    let (write_str_slot, write_fmt_slot) = agreed_slots?;
    if boundary_exposes_dyn_trait(table, trait_def) {
        return None;
    }
    Some(FmtWriteCha {
        trait_def,
        write_str_slot,
        write_fmt_slot,
        core_crate_ids,
    })
}

enum DynWriteLitSource {
    DirectStr {
        str_val: ValueId,
        dead_call: Option<ValueId>,
    },
    ConstArgs {
        const_root: ValueId,
        tree: ConstTree,
    },
    FromStrPair {
        tpl_root: ValueId,
        tpl_tree: ConstTree,
        len_root: ValueId,
        len_tree: ConstTree,
    },
    EncodedTemplate {
        tpl_root: ValueId,
        tpl_const_tree: Option<ConstTree>,
        dead_call: Option<ValueId>,
    },
}

pub(super) struct DynWriteLitSite {
    consumer: (RBlockId, usize),
    receiver_ty: TypeId,
    receiver_val: ValueId,
    args_operand: ValueId,
    extra_prune: Vec<ValueId>,
    source: DynWriteLitSource,
}

fn is_shared_str_ref_ty(types: &TypeTable, ty: TypeId) -> bool {
    let Some(TypeKind::Reference {
        mutable: false,
        pointee,
    }) = types.get(types.peeled(ty)).map(|d| &d.kind)
    else {
        return false;
    };
    matches!(
        types.get(types.peeled(*pointee)).map(|d| &d.kind),
        Some(TypeKind::Str)
    )
}

fn is_dyn_fmt_write_ty(types: &TypeTable, ty: TypeId, trait_def: DefinitionId) -> bool {
    let peeled = types.peeled(ty);
    !types.is_zst(peeled)
        && matches!(
            types.get(peeled).map(|d| &d.kind),
            Some(TypeKind::Dynamic {
                principal: Some(p),
                ..
            }) if p.def == trait_def
        )
}

fn mut_ref_dyn_fmt_write_pointee(
    types: &TypeTable,
    ty: TypeId,
    trait_def: DefinitionId,
) -> Option<TypeId> {
    let TypeKind::Reference {
        mutable: true,
        pointee,
    } = types.get(types.peeled(ty)).map(|d| &d.kind)?
    else {
        return None;
    };
    is_dyn_fmt_write_ty(types, *pointee, trait_def).then_some(*pointee)
}

fn chase_const_ptr_root<'a>(
    view: &'a View<'a>,
    mut at: ValueId,
) -> Option<(ValueId, &'a ConstTree)> {
    for _ in 0..16 {
        match &view.def(at)?.kind {
            OpKind::Const(tree) => return Some((at, tree)),
            OpKind::Copy(u) | OpKind::Move(u) => at = *u,
            OpKind::BorrowView {
                root: Root::Value(u),
                path,
                ..
            }
            | OpKind::RawView {
                root: Root::Value(u),
                path,
                ..
            } if is_borrow_or_reborrow(path) => at = *u,
            OpKind::Cast {
                kind:
                    CastKind::Transmute
                    | CastKind::PtrToPtr
                    | CastKind::PointerCoercion
                    | CastKind::Subtype,
                v,
                ..
            } => at = *v,
            OpKind::Aggregate {
                ty,
                variant: 0,
                active_field: None,
                fields,
            } if fields.len() == 1 && view.is_single_field_struct(*ty) => at = fields[0],
            _ => return None,
        }
    }
    None
}

fn find_single_literal_template_root(
    view: &View<'_>,
    v: ValueId,
) -> Option<(ValueId, Option<ConstTree>)> {
    if let Some((root, tree)) = chase_const_ptr_root(view, v) {
        if decode_const_single_literal_template(tree, view.interns).is_some() {
            return Some((root, Some(tree.clone())));
        }
    }
    let (root, bytes) = view.const_bytes_root(v)?;
    decode_single_literal_template_inner(&bytes, false)?;
    let const_tree = match &view.def(root)?.kind {
        OpKind::Const(tree) => Some(tree.clone()),
        _ => None,
    };
    Some((root, const_tree))
}

fn match_dyn_write_fmt_call(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    items: &crate::lower::js::host::ItemIndex,
    cha: &FmtWriteCha,
    op: &Op,
) -> Option<(TypeId, ValueId, ValueId, Vec<ValueId>)> {
    let OpKind::Call {
        callee,
        args,
        track_caller,
        ..
    } = &op.kind
    else {
        return None;
    };
    if track_caller.is_tracked() {
        return None;
    }
    let [recv, arguments] = args.as_slice() else {
        return None;
    };
    if func.values[*arguments].carrier != Carrier::Baseline {
        return None;
    }
    if let Some(res) = op.result {
        if func.values[res].carrier != Carrier::Baseline
            || write_ok_expr(&interns.types, interns, func.values[res].ty).is_err()
        {
            return None;
        }
    }
    match callee {
        RCallee::Virtual { slot, receiver } if *slot == cha.write_fmt_slot => {
            if !is_dyn_fmt_write_ty(&interns.types, *receiver, cha.trait_def)
                || func.values[*recv].carrier != Carrier::Baseline
            {
                return None;
            }
            mut_ref_dyn_fmt_write_pointee(&interns.types, func.values[*recv].ty, cha.trait_def)?;
            Some((*receiver, *recv, *arguments, Vec::new()))
        }
        RCallee::Direct { link_name, .. } => {
            let sym = interns.str(*link_name)?;
            let link_item = table.get(sym)?;
            if !is_authenticated_core_item(link_item, items, &cha.core_crate_ids) {
                return None;
            }
            let is_write_entry = matches!(
                link_item.debug_path.as_str(),
                "core::fmt::write"
                    | "std::fmt::write"
                    | "fmt::write"
                    | "core::fmt::Write::write_fmt"
                    | "std::fmt::Write::write_fmt"
                    | "fmt::Write::write_fmt"
                    | "<&mut W as core::fmt::Write>::write_fmt"
                    | "<&mut W as std::fmt::Write>::write_fmt"
                    | "<&mut W as fmt::Write>::write_fmt"
                    | "<&mut W as core::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                    | "<&mut W as std::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                    | "<&mut W as fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                    | "<W as core::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                    | "<W as std::fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
                    | "<W as fmt::Write::write_fmt::SpecWriteFmt>::spec_write_fmt"
            );
            if !is_write_entry {
                return None;
            }
            if let Some(dyn_ty) =
                mut_ref_dyn_fmt_write_pointee(&interns.types, func.values[*recv].ty, cha.trait_def)
            {
                if func.values[*recv].carrier != Carrier::Baseline {
                    return None;
                }
                return Some((dyn_ty, *recv, *arguments, Vec::new()));
            }
            None
        }
        _ => None,
    }
}

fn match_lit_args_call(
    view: &View<'_>,
    table: &BTreeMap<JsName, LinkItem>,
    items: &crate::lower::js::host::ItemIndex,
    cha: &FmtWriteCha,
    args_root: ValueId,
    extra_prune: &mut Vec<ValueId>,
) -> Option<DynWriteLitSource> {
    let OpKind::Call {
        callee: RCallee::Direct { item, link_name },
        args,
        track_caller,
        ..
    } = &view.def(args_root)?.kind
    else {
        return None;
    };
    if track_caller.is_tracked() {
        return None;
    }
    let sym = view.interns.str(*link_name)?;
    let link_item = table.get(sym)?;
    let is_core = is_authenticated_core_item(link_item, items, &cha.core_crate_ids);
    if is_core
        && matches!(
            link_item.debug_path.as_str(),
            "core::fmt::Arguments::from_str"
                | "std::fmt::Arguments::from_str"
                | "fmt::Arguments::from_str"
                | "core::fmt::Arguments::from_str_nonconst"
                | "std::fmt::Arguments::from_str_nonconst"
                | "fmt::Arguments::from_str_nonconst"
        )
    {
        let [str_val] = args.as_slice() else {
            return None;
        };
        if !is_shared_str_ref_ty(view.table, view.func.values[*str_val].ty)
            || view.func.values[*str_val].carrier != Carrier::Baseline
        {
            return None;
        }
        return Some(DynWriteLitSource::DirectStr {
            str_val: *str_val,
            dead_call: Some(args_root),
        });
    }
    if is_core
        && matches!(
            link_item.debug_path.as_str(),
            "core::fmt::Arguments::new_const"
                | "std::fmt::Arguments::new_const"
                | "fmt::Arguments::new_const"
        )
    {
        let [pieces] = args.as_slice() else {
            return None;
        };
        let (elems, spine) = view.list_elements(*pieces)?;
        let [str_val] = elems.as_slice() else {
            return None;
        };
        if !is_shared_str_ref_ty(view.table, view.func.values[*str_val].ty)
            || view.func.values[*str_val].carrier != Carrier::Baseline
        {
            return None;
        }
        extra_prune.extend(spine);
        return Some(DynWriteLitSource::DirectStr {
            str_val: *str_val,
            dead_call: Some(args_root),
        });
    }
    let is_args_new = items.get(item).and_then(|e| e.standard)
        == Some(StandardOperation::FormatArgsNew)
        || (is_core
            && matches!(
                link_item.debug_path.as_str(),
                "core::fmt::Arguments::new" | "std::fmt::Arguments::new" | "fmt::Arguments::new"
            ));
    if is_args_new {
        let [tpl, list] = args.as_slice() else {
            return None;
        };
        let (elems, list_spine) = view.list_elements(*list)?;
        if !elems.is_empty() {
            return None;
        }
        let (tpl_root, tpl_const_tree) = find_single_literal_template_root(view, *tpl)?;
        extra_prune.push(*tpl);
        extra_prune.extend(list_spine);
        return Some(DynWriteLitSource::EncodedTemplate {
            tpl_root,
            tpl_const_tree,
            dead_call: Some(args_root),
        });
    }
    None
}

fn match_lit_args_aggregate(
    view: &View<'_>,
    def: &Op,
    extra_prune: &mut Vec<ValueId>,
) -> Option<DynWriteLitSource> {
    let (tpl_val, args_field) = view.inlined_arguments_parts(def)?;
    extra_prune.push(tpl_val);
    extra_prune.push(args_field);
    if let Some((len_root, len_tree)) = chase_const_ptr_root(view, args_field) {
        if let Some(byte_len) = decode_odd_from_str_len(len_tree) {
            let (tpl_root, tpl_tree) = chase_const_ptr_root(view, tpl_val)?;
            if let ConstTree::Str(id) = tpl_tree {
                if is_shared_str_ref_ty(view.table, view.func.values[tpl_root].ty)
                    && view.func.values[tpl_root].carrier == Carrier::Baseline
                    && view.interns.str(*id).is_some_and(|s| s.len() == byte_len)
                {
                    return Some(DynWriteLitSource::DirectStr {
                        str_val: tpl_root,
                        dead_call: None,
                    });
                }
            }
            if decode_from_str_template(tpl_tree, byte_len, view.interns).is_some() {
                return Some(DynWriteLitSource::FromStrPair {
                    tpl_root,
                    tpl_tree: tpl_tree.clone(),
                    len_root,
                    len_tree: len_tree.clone(),
                });
            }
            return None;
        }
    }
    let (elems, list_spine) = view.list_elements(args_field)?;
    if !elems.is_empty() {
        return None;
    }
    let (tpl_root, tpl_const_tree) = find_single_literal_template_root(view, tpl_val)?;
    extra_prune.extend(list_spine);
    Some(DynWriteLitSource::EncodedTemplate {
        tpl_root,
        tpl_const_tree,
        dead_call: None,
    })
}

fn match_zero_placeholder_lit_args(
    view: &View<'_>,
    table: &BTreeMap<JsName, LinkItem>,
    items: &crate::lower::js::host::ItemIndex,
    cha: &FmtWriteCha,
    args_operand: ValueId,
) -> Option<(DynWriteLitSource, Vec<ValueId>)> {
    let mut extra_prune = Vec::new();
    let mut args_root = args_operand;
    loop {
        extra_prune.push(args_root);
        match view.def(args_root).map(|op| &op.kind) {
            Some(OpKind::Copy(inner) | OpKind::Move(inner)) => args_root = *inner,
            _ => break,
        }
    }
    let def = view.def(args_root)?;
    let source = match &def.kind {
        OpKind::Call { .. } => {
            match_lit_args_call(view, table, items, cha, args_root, &mut extra_prune)?
        }
        OpKind::Const(tree) => {
            if !is_arguments_struct_ty(view.table, view.interns, view.func.values[args_root].ty)
                || decode_const_from_str_arguments(tree, view.interns).is_none()
            {
                return None;
            }
            DynWriteLitSource::ConstArgs {
                const_root: args_root,
                tree: tree.clone(),
            }
        }
        OpKind::Aggregate { .. } => match_lit_args_aggregate(view, def, &mut extra_prune)?,
        _ => return None,
    };
    Some((source, extra_prune))
}

pub(super) fn analyze_dyn_write_fmt_literals(
    func: &Func,
    interns: &Interns,
    table: &BTreeMap<JsName, LinkItem>,
    items: &crate::lower::js::host::ItemIndex,
    cha: &FmtWriteCha,
) -> Vec<DynWriteLitSite> {
    let view = View::new(func, &interns.types, interns);
    let mut sites = Vec::new();
    for (b, block) in func.blocks.iter_enumerated() {
        for (i, op) in block.all_ops().enumerate() {
            let Some((receiver_ty, receiver_val, args_operand, mut extra_prune)) =
                match_dyn_write_fmt_call(func, interns, table, items, cha, op)
            else {
                continue;
            };
            let Some((source, args_prune)) =
                match_zero_placeholder_lit_args(&view, table, items, cha, args_operand)
            else {
                continue;
            };
            extra_prune.extend(args_prune);
            sites.push(DynWriteLitSite {
                consumer: (b, i),
                receiver_ty,
                receiver_val,
                args_operand,
                extra_prune,
                source,
            });
        }
    }
    sites
}

struct DynLitEmitCx<'a> {
    uses: &'a BTreeMap<ValueId, u32>,
    reused_roots: BTreeSet<ValueId>,
}

impl DynLitEmitCx<'_> {
    fn alloc_const(
        &mut self,
        cand: &mut Func,
        ops: &mut Vec<Op>,
        root: ValueId,
        tree: &ConstTree,
        origin: OriginId,
    ) -> ValueId {
        if self.uses.get(&root).copied().unwrap_or(0) == 1 && self.reused_roots.insert(root) {
            return root;
        }
        let ty = cand.values[root].ty;
        let v = cand.values.push(ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin,
        });
        ops.push(Op {
            result: Some(v),
            origin,
            kind: OpKind::Const(tree.clone()),
        });
        v
    }

    fn emit_format_lit(
        &mut self,
        cand: &mut Func,
        ops: &mut Vec<Op>,
        site: &DynWriteLitSite,
        origin: OriginId,
        dead_calls: &mut BTreeSet<ValueId>,
    ) -> Option<ValueId> {
        let push_nop_lit = |cand: &mut Func, ops: &mut Vec<Op>, args: Vec<ValueId>| {
            let v_lit = cand.values.push(ValueDef {
                ty: cand.values[site.args_operand].ty,
                carrier: Carrier::FmtKernel,
                origin,
            });
            ops.push(Op {
                result: Some(v_lit),
                origin,
                kind: OpKind::Call {
                    callee: RCallee::Nop,
                    args,
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::FormatArgsNew),
                },
            });
            v_lit
        };
        match &site.source {
            DynWriteLitSource::DirectStr { str_val, dead_call } => {
                if let Some(call_val) = *dead_call {
                    dead_calls.insert(call_val);
                }
                Some(*str_val)
            }
            DynWriteLitSource::ConstArgs { const_root, tree } => {
                let c_val = self.alloc_const(cand, ops, *const_root, tree, origin);
                Some(push_nop_lit(cand, ops, vec![c_val]))
            }
            DynWriteLitSource::FromStrPair {
                tpl_root,
                tpl_tree,
                len_root,
                len_tree,
            } => {
                let t_val = self.alloc_const(cand, ops, *tpl_root, tpl_tree, origin);
                let l_val = self.alloc_const(cand, ops, *len_root, len_tree, origin);
                Some(push_nop_lit(cand, ops, vec![t_val, l_val]))
            }
            DynWriteLitSource::EncodedTemplate {
                tpl_root,
                tpl_const_tree,
                dead_call,
            } => {
                let t_val = if let Some(tree) = tpl_const_tree {
                    self.alloc_const(cand, ops, *tpl_root, tree, origin)
                } else if self.uses.get(tpl_root).copied().unwrap_or(0) == 1
                    && self.reused_roots.insert(*tpl_root)
                {
                    *tpl_root
                } else {
                    return None;
                };
                if let Some(call_val) = *dead_call {
                    dead_calls.insert(call_val);
                }
                Some(push_nop_lit(cand, ops, vec![t_val]))
            }
        }
    }
}

pub(super) fn apply_dyn_write_fmt_literals(
    candidate: &mut Func,
    orig_func: &Func,
    dyn_sites: &[DynWriteLitSite],
    cha: &FmtWriteCha,
    prune_roots: &mut Vec<ValueId>,
    dead_calls: &mut BTreeSet<ValueId>,
) -> bool {
    if dyn_sites.is_empty() {
        return false;
    }
    let uses = use_counts(orig_func);
    let mut emit_cx = DynLitEmitCx {
        uses: &uses,
        reused_roots: BTreeSet::new(),
    };
    let mut ordered: Vec<&DynWriteLitSite> = dyn_sites.iter().collect();
    // Process in descending `(block, op_idx)` order so inserting plain ops before a consumer never
    // shifts indices of earlier unvisited consumers in the same block.
    ordered.sort_by_key(|a| std::cmp::Reverse((a.consumer.0 .0, a.consumer.1)));

    let mut applied_any = false;
    for site in ordered {
        let (blk, orig_idx) = site.consumer;
        let origin = candidate.blocks[blk]
            .op(orig_idx)
            .map_or(OriginId(0), |op| op.origin);
        let mut inserted_ops = Vec::new();
        let Some(lit_val) =
            emit_cx.emit_format_lit(candidate, &mut inserted_ops, site, origin, dead_calls)
        else {
            continue;
        };
        let shift = inserted_ops.len();
        if shift > 0 {
            candidate.blocks[blk]
                .plain_ops
                .splice(orig_idx..orig_idx, inserted_ops);
        }
        if let Some(mut op) = candidate.blocks[blk].op_mut(orig_idx + shift) {
            op.set_call_like_kind(CallLikeThrowingOpKind::Call {
                callee: RCallee::Virtual {
                    slot: cha.write_str_slot,
                    receiver: site.receiver_ty,
                },
                args: vec![site.receiver_val, lit_val],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            });
            prune_roots.push(site.args_operand);
            prune_roots.extend(site.extra_prune.iter().copied());
            applied_any = true;
        }
    }
    applied_any
}
