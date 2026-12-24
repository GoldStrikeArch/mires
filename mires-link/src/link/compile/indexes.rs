//! Scoped and whole-program item, drop-glue, and vtable indexes for lowering and analysis.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::semantic::{BodySemantic, StandardOperation};
use crate::lower::js::host::{DropGlueIndex, ItemEntry, ItemIndex, VecOobAssertIndex};
use crate::lower::js::unsize::VtableIndex;

use super::stage6_synth::str_range_from;

const SCOPED_INDEX_MIN_TABLE: usize = 1_024;

fn use_scoped_indexes(table_len: usize, work_len: usize) -> bool {
    table_len > SCOPED_INDEX_MIN_TABLE && work_len.saturating_mul(8) < table_len
}

#[derive(Default)]
struct BodyIndexNeeds<'a> {
    item_ids: BTreeSet<mires_object::jir::semantic::ItemId>,
    direct_link_names: BTreeSet<&'a str>,
    needs_vtable: bool,
    needs_drop_glue: bool,
}

fn record_direct_ref<'a>(
    direct: mires_object::jir::semantic::DirectItemRef,
    interns: Option<&'a mires_object::jir::interns::Interns>,
    needs: &mut BodyIndexNeeds<'a>,
) {
    needs.item_ids.insert(direct.item);
    if let Some(link_name) = interns.and_then(|i| i.str(direct.link_name)) {
        needs.direct_link_names.insert(link_name);
    }
}

fn record_fn_or_closure_ty<'a>(
    interns: &'a mires_object::jir::interns::Interns,
    ty: mires_object::jir::types::TypeId,
    needs: &mut BodyIndexNeeds<'a>,
) {
    use mires_object::jir::semantic::ItemId;
    use mires_object::jir::types::TypeKind;
    let peeled = interns.types.peeled(ty);
    for candidate_ty in [ty, peeled] {
        let Some(desc) = interns.types.get(candidate_ty) else {
            continue;
        };
        match &desc.kind {
            TypeKind::Closure {
                def,
                fn_pointer_shim,
                ..
            } => {
                needs.item_ids.insert(ItemId {
                    definition: *def,
                    instantiation: candidate_ty.0,
                });
                if let Some(shim) = fn_pointer_shim {
                    record_direct_ref(*shim, Some(interns), needs);
                }
            }
            TypeKind::FnDef { def, instance, .. } => {
                needs.item_ids.insert(ItemId {
                    definition: *def,
                    instantiation: candidate_ty.0,
                });
                if let Some(direct) = instance {
                    record_direct_ref(*direct, Some(interns), needs);
                }
            }
            _ => {}
        }
    }
}

fn collect_global_ref_needs<'a>(
    target: &mires_object::jir::semantic::GlobalReference,
    interns: Option<&'a mires_object::jir::interns::Interns>,
    needs: &mut BodyIndexNeeds<'a>,
) {
    use mires_object::jir::semantic::GlobalReference;
    match target {
        GlobalReference::Function(direct) => record_direct_ref(*direct, interns, needs),
        GlobalReference::Static(_) | GlobalReference::Type(_) => {}
    }
}

fn collect_const_tree_needs<'a>(
    root: &mires_object::jir::semantic::ConstTree,
    interns: Option<&'a mires_object::jir::interns::Interns>,
    needs: &mut BodyIndexNeeds<'a>,
) {
    use mires_object::jir::semantic::ConstTree;
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            ConstTree::Unit
            | ConstTree::Scalar { .. }
            | ConstTree::Str(_)
            | ConstTree::Address(_)
            | ConstTree::SliceAddress { .. }
            | ConstTree::StaticField { .. }
            | ConstTree::StaticSlice { .. } => {}
            ConstTree::Global { target, offset: _ } => {
                collect_global_ref_needs(target, interns, needs);
            }
            ConstTree::Reference(inner) | ConstTree::Dyn { data: inner, .. } => {
                stack.push(inner);
            }
            ConstTree::Aggregate(items)
            | ConstTree::Slice(items)
            | ConstTree::ConstSlot {
                elements: items, ..
            } => {
                stack.extend(items.iter());
            }
            ConstTree::Variant { variant: _, fields } => {
                stack.extend(fields.iter());
            }
        }
    }
}

fn collect_operand_needs<'a>(
    op: &mires_object::jir::semantic::Operand,
    interns: Option<&'a mires_object::jir::interns::Interns>,
    needs: &mut BodyIndexNeeds<'a>,
) {
    use mires_object::jir::semantic::{Constant, OperandKind};
    match &op.kind {
        OperandKind::Copy(_) | OperandKind::Move(_) | OperandKind::RuntimeCheck(_) => {}
        OperandKind::Constant(constant) => match constant {
            Constant::ZeroSized | Constant::Scalar { .. } | Constant::String(_) => {}
            Constant::Pointer { target, offset: _ } => {
                collect_global_ref_needs(target, interns, needs);
            }
            Constant::Memory(tree) => collect_const_tree_needs(tree, interns, needs),
        },
    }
}

fn collect_rvalue_needs<'a>(
    value: &mires_object::jir::semantic::Rvalue,
    interns: Option<&'a mires_object::jir::interns::Interns>,
    needs: &mut BodyIndexNeeds<'a>,
) {
    use mires_object::jir::semantic::{CastKind, Rvalue};
    match value {
        Rvalue::Use(op)
        | Rvalue::Repeat { value: op, .. }
        | Rvalue::Unary { value: op, .. }
        | Rvalue::WrapUnsafeBinder(op) => collect_operand_needs(op, interns, needs),
        Rvalue::Cast {
            kind,
            value,
            result: _,
        } => {
            if matches!(kind, CastKind::PointerCoercion) {
                needs.needs_vtable = true;
            }
            collect_operand_needs(value, interns, needs);
        }
        Rvalue::Binary { op: _, left, right } => {
            collect_operand_needs(left, interns, needs);
            collect_operand_needs(right, interns, needs);
        }
        Rvalue::Aggregate {
            kind: _,
            result: _,
            operands,
        } => {
            for op in operands {
                collect_operand_needs(op, interns, needs);
            }
        }
        Rvalue::Reference { .. }
        | Rvalue::RawPointer { .. }
        | Rvalue::Discriminant(_)
        | Rvalue::CopyForDeref(_)
        | Rvalue::Reborrow { .. } => {}
    }
}

fn collect_stmt_needs<'a>(
    kind: &mires_object::jir::semantic::StatementKind,
    interns: Option<&'a mires_object::jir::interns::Interns>,
    needs: &mut BodyIndexNeeds<'a>,
) {
    use mires_object::jir::semantic::StatementKind;
    match kind {
        StatementKind::Assign {
            destination: _,
            value,
        } => collect_rvalue_needs(value, interns, needs),
        StatementKind::Assume(op) => collect_operand_needs(op, interns, needs),
        StatementKind::CopyNonOverlapping {
            source,
            destination,
            count,
        } => {
            collect_operand_needs(source, interns, needs);
            collect_operand_needs(destination, interns, needs);
            collect_operand_needs(count, interns, needs);
        }
        StatementKind::SetDiscriminant { .. }
        | StatementKind::StorageLive(_)
        | StatementKind::StorageDead(_)
        | StatementKind::Nop => {}
    }
}

fn collect_terminator_needs<'a>(
    term: &mires_object::jir::semantic::Terminator,
    interns: Option<&'a mires_object::jir::interns::Interns>,
    needs: &mut BodyIndexNeeds<'a>,
) {
    use mires_object::jir::semantic::{CallSemantic, Callee, DropGlue, HostPayload, Terminator};
    use mires_object::jir::types::TypeKind;
    match term {
        Terminator::Switch {
            discriminant,
            targets: _,
            otherwise: _,
        } => collect_operand_needs(discriminant, interns, needs),
        Terminator::Call(call) => {
            let mut is_host_call = false;
            match &call.callee {
                Callee::Direct(direct) => {
                    record_direct_ref(*direct, interns, needs);
                    if interns
                        .and_then(|i| i.str(direct.link_name))
                        .is_some_and(crate::lower::js::host::is_marker_name)
                    {
                        is_host_call = true;
                    }
                }
                Callee::Indirect {
                    function,
                    signature: _,
                } => collect_operand_needs(function, interns, needs),
                Callee::Intrinsic {
                    name: _,
                    types: _,
                    fallback,
                } => {
                    if let Some(direct) = fallback {
                        record_direct_ref(*direct, interns, needs);
                    }
                }
                Callee::Foreign { .. }
                | Callee::Virtual { .. }
                | Callee::Runtime { .. }
                | Callee::Nop => {}
            }
            match &call.semantic {
                CallSemantic::Host(payload) => {
                    is_host_call = true;
                    match payload {
                        HostPayload::Marker {
                            section: _,
                            def: _,
                            helpers,
                        } => {
                            for &(_, direct) in helpers {
                                record_direct_ref(direct, interns, needs);
                            }
                        }
                        HostPayload::Extern(_)
                        | HostPayload::Block(_)
                        | HostPayload::Map { .. } => {}
                    }
                }
                CallSemantic::Ordinary
                | CallSemantic::GlobalAllocator
                | CallSemantic::RawParts
                | CallSemantic::Standard(_) => {}
            }
            if is_host_call {
                needs.needs_drop_glue = true;
                if let Some(interns) = interns {
                    for arg in &call.arguments {
                        record_fn_or_closure_ty(interns, arg.ty, needs);
                        if let Some(TypeKind::Reference { pointee, .. }) = interns
                            .types
                            .get(interns.types.peeled(arg.ty))
                            .map(|d| &d.kind)
                        {
                            record_fn_or_closure_ty(interns, *pointee, needs);
                        }
                    }
                }
            }
            for arg in &call.arguments {
                collect_operand_needs(arg, interns, needs);
            }
        }
        Terminator::Drop {
            place: _,
            target: _,
            unwind: _,
            replace: _,
            async_drop: _,
            glue,
        } => match glue {
            DropGlue::Direct(direct) => record_direct_ref(*direct, interns, needs),
            DropGlue::None | DropGlue::Dynamic => {}
        },
        Terminator::Assert {
            condition,
            expected: _,
            message,
            target: _,
            unwind: _,
            track_caller: _,
        } => {
            collect_operand_needs(condition, interns, needs);
            message.for_each_operand(|op| collect_operand_needs(op, interns, needs));
        }
        Terminator::Goto(_)
        | Terminator::Return
        | Terminator::Unreachable
        | Terminator::UnwindResume
        | Terminator::UnwindTerminate(_)
        | Terminator::FalseEdge { .. }
        | Terminator::FalseUnwind { .. } => {}
    }
}

/// Exhaustively collects every `ItemId` (and `VtableIndex` / `DropGlueIndex` demand) that
/// lowering, inlining, or devirtualization of `body` can query.
fn collect_body_item_ids_and_needs<'a>(
    body: &mires_object::jir::semantic::Body,
    interns: Option<&'a mires_object::jir::interns::Interns>,
    needs: &mut BodyIndexNeeds<'a>,
) {
    use mires_object::jir::semantic::{Body, VtableMethod};
    use mires_object::jir::types::TypeKind;
    match body {
        Body::Function(func) => {
            needs.item_ids.insert(func.item);
            if let Some(interns) = interns {
                for &arg_ty in &func.signature.arguments {
                    if let Some(TypeKind::Reference { pointee, .. }) =
                        interns.types.get(arg_ty).map(|d| &d.kind)
                    {
                        if let Some(TypeKind::FnDef {
                            instance: Some(direct),
                            ..
                        }) = interns.types.get(*pointee).map(|d| &d.kind)
                        {
                            record_direct_ref(*direct, Some(interns), needs);
                        }
                    }
                }
            }
            for block in &func.blocks {
                for stmt in &block.statements {
                    collect_stmt_needs(&stmt.kind, interns, needs);
                }
                collect_terminator_needs(&block.terminator, interns, needs);
            }
        }
        Body::Static(stat) => {
            needs.item_ids.insert(stat.item);
            collect_const_tree_needs(&stat.init, interns, needs);
        }
        Body::Vtable(vtable) => {
            needs.item_ids.insert(vtable.item);
            if let Some(direct) = vtable.drop_in_place {
                record_direct_ref(direct, interns, needs);
            }
            for method in &vtable.methods {
                match method {
                    VtableMethod::Method(direct) => record_direct_ref(*direct, interns, needs),
                    VtableMethod::Vacant | VtableMethod::TraitVPtr(_) => {}
                }
            }
        }
    }
}

fn scan_item_for_core_ids(
    item: &LinkItem,
    auth_core: &mut BTreeSet<u64>,
    named_core: &mut BTreeSet<u64>,
) {
    let Some(body_ref) = item.jir.body_ref() else {
        return;
    };
    let crate_id = body_ref.item().definition.crate_id;
    if matches!(
        body_ref.semantic(),
        Some(BodySemantic::Standard(op)) if crate::analysis::std_index::is_core_std_op(op)
    ) {
        auth_core.insert(crate_id);
    }
    if let Some(func) = body_ref.as_decoded().and_then(crate::jir::Body::as_fn) {
        for block in &func.blocks {
            if let mires_object::jir::semantic::Terminator::Call(call) = &block.terminator {
                if let mires_object::jir::semantic::CallSemantic::Standard(op) = call.semantic {
                    if crate::analysis::std_index::is_core_std_op(op) {
                        if let mires_object::jir::semantic::Callee::Direct(callee_ref) =
                            &call.callee
                        {
                            auth_core.insert(callee_ref.item.definition.crate_id);
                        }
                    }
                }
            }
        }
    }
    if item.crate_name == "core" {
        if let Some(interns) = item.jir.interns() {
            let (origin_crate, _) = crate::lower::semantic_ops::item_origin_info(item, interns);
            if origin_crate == "core" {
                named_core.insert(crate_id);
            }
        }
    }
}

fn discover_core_crate_ids_from_entries(entries: &[(&JsName, &LinkItem)]) -> BTreeSet<u64> {
    let n = entries.len();
    let threads = crate::par::num_threads();
    if n > SCOPED_INDEX_MIN_TABLE && threads > 1 {
        let n_chunks = (threads * 4).clamp(1, n);
        let chunk_size = n.div_ceil(n_chunks).max(1);
        let ranges: Vec<std::ops::Range<usize>> = (0..n)
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(n))
            .collect();
        let partials = crate::par::map(&ranges, |range| {
            let mut auth = BTreeSet::new();
            let mut named = BTreeSet::new();
            for &(_, item) in &entries[range.clone()] {
                scan_item_for_core_ids(item, &mut auth, &mut named);
            }
            (auth, named)
        });
        let mut auth_core = BTreeSet::new();
        let mut named_core = BTreeSet::new();
        for (auth, named) in partials {
            auth_core.extend(auth);
            named_core.extend(named);
        }
        if !auth_core.is_empty() {
            auth_core
        } else {
            named_core
        }
    } else {
        let mut auth_core = BTreeSet::new();
        let mut named_core = BTreeSet::new();
        for &(_, item) in entries {
            scan_item_for_core_ids(item, &mut auth_core, &mut named_core);
        }
        if !auth_core.is_empty() {
            auth_core
        } else {
            named_core
        }
    }
}

fn discover_core_crate_ids_full(table: &BTreeMap<JsName, LinkItem>) -> BTreeSet<u64> {
    if table.len() <= SCOPED_INDEX_MIN_TABLE {
        return crate::link::collect_panic_location_context(table).1;
    }
    if crate::par::num_threads() > 1 {
        let entries: Vec<(&JsName, &LinkItem)> = table.iter().collect();
        discover_core_crate_ids_from_entries(&entries)
    } else {
        let mut auth_core = BTreeSet::new();
        let mut named_core = BTreeSet::new();
        for item in table.values() {
            scan_item_for_core_ids(item, &mut auth_core, &mut named_core);
        }
        if !auth_core.is_empty() {
            auth_core
        } else {
            named_core
        }
    }
}

fn discover_core_crate_ids_fast<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    candidates: &mut Vec<(&'a JsName, &'a LinkItem)>,
    seen_candidates: &mut BTreeSet<&'a JsName>,
) -> BTreeSet<u64> {
    let mut auth_core = BTreeSet::new();
    let mut named_core = BTreeSet::new();
    for &(_, item) in candidates.iter() {
        scan_item_for_core_ids(item, &mut auth_core, &mut named_core);
    }
    if !auth_core.is_empty() {
        let mut missing_cids: BTreeSet<u64> = auth_core
            .iter()
            .copied()
            .filter(|cid| {
                !candidates.iter().any(|(_, item)| {
                    item.jir
                        .summary()
                        .and_then(|s| s.key.item)
                        .is_some_and(|id| id.definition.crate_id == *cid)
                })
            })
            .collect();
        if !missing_cids.is_empty() {
            for (k, item) in table
                .range::<str, _>(str_range_from("core$"))
                .take_while(|(k, _)| k.as_str().starts_with("core$"))
            {
                if let Some(id) = item.jir.summary().and_then(|s| s.key.item) {
                    if missing_cids.remove(&id.definition.crate_id) {
                        if seen_candidates.insert(k) {
                            candidates.push((k, item));
                        }
                        if missing_cids.is_empty() {
                            break;
                        }
                    }
                }
            }
        }
        return auth_core;
    }

    let mut core_summary_cids: BTreeSet<u64> = BTreeSet::new();
    let mut saw_any_core_prefix = false;
    let mut first_decoded_core: Option<(&'a JsName, &'a LinkItem)> = None;
    for (k, item) in table
        .range::<str, _>(str_range_from("core$"))
        .take_while(|(k, _)| k.as_str().starts_with("core$"))
    {
        saw_any_core_prefix = true;
        if item.crate_name == "core" {
            if let Some(id) = item.jir.summary().and_then(|s| s.key.item) {
                core_summary_cids.insert(id.definition.crate_id);
            }
        }
        if item.jir.has_body_or_header() {
            scan_item_for_core_ids(item, &mut auth_core, &mut named_core);
            if item.crate_name == "core" && first_decoded_core.is_none() {
                first_decoded_core = Some((k, item));
            }
        }
    }
    if let Some((k, item)) = first_decoded_core {
        if seen_candidates.insert(k) {
            candidates.push((k, item));
        }
    }
    if !auth_core.is_empty() {
        return auth_core;
    }
    if core_summary_cids.len() > 1
        || named_core.len() > 1
        || (!named_core.is_empty()
            && !core_summary_cids.is_empty()
            && named_core != core_summary_cids)
        || !saw_any_core_prefix
    {
        return discover_core_crate_ids_full(table);
    }
    named_core
}

fn build_item_entry(
    name: &JsName,
    item: &LinkItem,
    core_crate_ids: &BTreeSet<u64>,
) -> Option<(mires_object::jir::semantic::ItemId, ItemEntry)> {
    let summary = item.jir.summary()?;
    let id = summary.key.item?;
    let abi = summary.abi().unwrap_or_default();
    let caller_location_def = item
        .jir
        .body_ref()
        .zip(item.jir.interns())
        .and_then(|(body, interns)| crate::link::item_caller_location_def(body, interns));
    let is_zst_closure_receiver = item
        .jir
        .fn_signature()
        .and_then(|sig| sig.arguments.first().copied())
        .zip(item.jir.interns())
        .is_some_and(|(first, interns)| {
            interns.types.is_zst(first)
                && matches!(
                    crate::lower::js::value::kind(&interns.types, interns.types.peeled(first)),
                    Some(crate::jir::types::TypeKind::Closure { .. })
                )
        });
    Some((
        id,
        ItemEntry {
            name: name.as_str().to_owned(),
            params: summary.abi().map(|abi| abi.parameters as usize),
            result: item.jir.fn_signature().map(|sig| sig.result),
            arguments: item
                .jir
                .fn_signature()
                .map(|sig| sig.arguments.clone())
                .unwrap_or_default(),
            caller_location: abi.caller_location,
            caller_location_def,
            is_core: core_crate_ids.contains(&id.definition.crate_id),
            is_zst_closure_receiver,
            standard: match item.jir.semantic() {
                Some(BodySemantic::Standard(operation)) => Some(operation),
                _ => None,
            },
        },
    ))
}

fn insert_item_index_entry(
    name: &JsName,
    item: &LinkItem,
    core_crate_ids: &BTreeSet<u64>,
    items: &mut ItemIndex,
    drop_glue: &mut DropGlueIndex,
    vtables: &mut VtableIndex,
) {
    if let Some((id, entry)) = build_item_entry(name, item, core_crate_ids) {
        items.insert(id, entry);
    }
    if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
        drop_glue.insert(ty, name.as_str().to_owned());
    }
    if let Some(vtable) = item.jir.body().and_then(crate::jir::Body::as_vtable) {
        vtables.insert(
            (vtable.concrete, vtable.trait_ref),
            name.as_str().to_owned(),
        );
    }
}

pub(super) fn refresh_index_entries_for_names(
    table: &BTreeMap<JsName, LinkItem>,
    names: &[JsName],
    core_crate_ids: &BTreeSet<u64>,
    items: &mut ItemIndex,
    drop_glue: &mut DropGlueIndex,
    vtables: &mut VtableIndex,
) {
    for name in names {
        if let Some((k, item)) = table.get_key_value(name) {
            insert_item_index_entry(k, item, core_crate_ids, items, drop_glue, vtables);
        }
    }
}

fn push_candidate<'a>(
    table: &'a BTreeMap<JsName, LinkItem>,
    name: &JsName,
    seen: &mut BTreeSet<&'a JsName>,
    out: &mut Vec<(&'a JsName, &'a LinkItem)>,
) -> Option<(&'a JsName, &'a LinkItem)> {
    let (k, item) = table.get_key_value(name)?;
    if seen.insert(k) {
        out.push((k, item));
    }
    Some((k, item))
}

pub(super) struct ScopedIndexes {
    pub(super) items: ItemIndex,
    pub(super) drop_glue: DropGlueIndex,
    pub(super) vtables: VtableIndex,
    pub(super) vec_oob_asserts: VecOobAssertIndex,
    core_crate_ids: BTreeSet<u64>,
    pub(super) needs_vtable: bool,
    pub(super) needs_drop_glue: bool,
}

fn is_vec_oob_assert_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::VecRemove
            | StandardOperation::VecSwapRemove
            | StandardOperation::VecInsert
            | StandardOperation::VecSplitOff
    )
}

fn is_vec_oob_assert_helper(item: &LinkItem) -> bool {
    use mires_object::jir::types::{IntWidth, TypeKind};
    if matches!(item.jir.semantic(), Some(BodySemantic::Standard(_))) {
        return false;
    }
    let Some(summary) = item.jir.summary() else {
        return false;
    };
    let Some(abi) = summary.abi() else {
        return false;
    };
    if abi.spread.is_some() || abi.parameters as usize != 2 + usize::from(abi.caller_location) {
        return false;
    }
    let (Some(sig), Some(interns)) = (item.jir.fn_signature(), item.jir.interns()) else {
        return false;
    };
    if sig.arguments.len() != 2 {
        return false;
    }
    let is_usize = |ty| {
        matches!(
            interns.types.get(interns.types.peeled(ty)).map(|d| &d.kind),
            Some(TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            })
        )
    };
    is_usize(sig.arguments[0])
        && is_usize(sig.arguments[1])
        && matches!(
            interns
                .types
                .get(interns.types.peeled(sig.result))
                .map(|d| &d.kind),
            Some(TypeKind::Never)
        )
}

fn discover_vec_oob_assert_for_item(
    table: &BTreeMap<JsName, LinkItem>,
    vec_item: &LinkItem,
    op: StandardOperation,
) -> Option<mires_object::jir::semantic::ItemId> {
    use mires_object::jir::semantic::{Callee, ItemId, Terminator};
    let vec_id = vec_item.jir.summary()?.key.item?;
    let vec_crate = vec_id.definition.crate_id;
    let mut stack: Vec<(&LinkItem, u8)> = vec![(vec_item, 0)];
    let mut visited: BTreeSet<ItemId> = BTreeSet::from([vec_id]);
    let mut found: BTreeSet<ItemId> = BTreeSet::new();
    while let Some((cur, depth)) = stack.pop() {
        let Some(interns) = cur.jir.interns() else {
            continue;
        };
        let Some(func) = cur.jir.body().and_then(crate::jir::Body::as_fn) else {
            continue;
        };
        for block in &func.blocks {
            let Terminator::Call(call) = &block.terminator else {
                continue;
            };
            let Callee::Direct(callee_ref) = &call.callee else {
                continue;
            };
            if callee_ref.item.definition.crate_id != vec_crate {
                continue;
            }
            let Some(link_name) = interns.str(callee_ref.link_name) else {
                continue;
            };
            let Some(callee_item) = table.get(link_name) else {
                continue;
            };
            if is_vec_oob_assert_helper(callee_item) {
                found.insert(callee_ref.item);
            } else if depth == 0
                && op == StandardOperation::VecInsert
                && visited.insert(callee_ref.item)
            {
                stack.push((callee_item, 1));
            }
        }
    }
    (found.len() == 1).then(|| *found.iter().next().expect("checked len == 1"))
}

fn collect_vec_oob_asserts<'a>(
    table: &BTreeMap<JsName, LinkItem>,
    entries: impl IntoIterator<Item = &'a LinkItem>,
) -> VecOobAssertIndex {
    let mut asserts = VecOobAssertIndex::new();
    for item in entries {
        let Some(BodySemantic::Standard(op)) = item.jir.semantic() else {
            continue;
        };
        if !is_vec_oob_assert_op(op) {
            continue;
        }
        let Some(vec_id) = item.jir.summary().and_then(|s| s.key.item) else {
            continue;
        };
        if let Some(assert_id) = discover_vec_oob_assert_for_item(table, item, op) {
            asserts.insert(vec_id, assert_id);
        }
    }
    asserts
}

pub(super) fn build_scoped_indexes_inner(
    table: &BTreeMap<JsName, LinkItem>,
    work_names: &[JsName],
    extra_seed_names: Option<&BTreeSet<JsName>>,
) -> ScopedIndexes {
    let mut candidates: Vec<(&JsName, &LinkItem)> =
        Vec::with_capacity(work_names.len().saturating_mul(4));
    let mut seen_candidates: BTreeSet<&JsName> = BTreeSet::new();

    for name in work_names {
        let Some((_, item)) = push_candidate(table, name, &mut seen_candidates, &mut candidates)
        else {
            continue;
        };
        for dep in &item.refs {
            if let Some((_, dep_item)) =
                push_candidate(table, dep, &mut seen_candidates, &mut candidates)
            {
                if matches!(
                    dep_item.kind,
                    ItemKind::Vtable | ItemKind::Static | ItemKind::Const
                ) {
                    for hop in &dep_item.refs {
                        push_candidate(table, hop, &mut seen_candidates, &mut candidates);
                    }
                }
                if let Some(BodySemantic::Standard(op)) = dep_item.jir.semantic() {
                    if is_vec_oob_assert_op(op) {
                        for hop in &dep_item.refs {
                            if let Some((_, hop_item)) =
                                push_candidate(table, hop, &mut seen_candidates, &mut candidates)
                            {
                                if op == StandardOperation::VecInsert {
                                    for hop2 in &hop_item.refs {
                                        push_candidate(
                                            table,
                                            hop2,
                                            &mut seen_candidates,
                                            &mut candidates,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(seeds) = extra_seed_names {
        for seed in seeds {
            if let Some((_, seed_item)) =
                push_candidate(table, seed, &mut seen_candidates, &mut candidates)
            {
                for dep in &seed_item.refs {
                    push_candidate(table, dep, &mut seen_candidates, &mut candidates);
                }
            }
        }
    }
    // Include decoded `core$panic$` items (e.g. `core::panic::Location::caller`) so
    // `caller_location_def` and `core` crate identity stay intact for panic-location keys.
    for (k, item) in table
        .range::<str, _>(str_range_from("core$panic$"))
        .take_while(|(k, _)| k.as_str().starts_with("core$panic$"))
    {
        if item.jir.has_body_or_header() && seen_candidates.insert(k) {
            candidates.push((k, item));
        }
    }

    let core_crate_ids = discover_core_crate_ids_fast(table, &mut candidates, &mut seen_candidates);
    if !core_crate_ids.is_empty() {
        let mut missing_core_cids: BTreeSet<u64> = core_crate_ids
            .iter()
            .copied()
            .filter(|cid| {
                !candidates.iter().any(|(_, item)| {
                    item.jir
                        .summary()
                        .and_then(|s| s.key.item)
                        .is_some_and(|id| id.definition.crate_id == *cid)
                })
            })
            .collect();
        if !missing_core_cids.is_empty() {
            for (k, item) in table {
                if let Some(id) = item.jir.summary().and_then(|s| s.key.item) {
                    if missing_core_cids.remove(&id.definition.crate_id) {
                        if seen_candidates.insert(k) {
                            candidates.push((k, item));
                        }
                        if missing_core_cids.is_empty() {
                            break;
                        }
                    }
                }
            }
        }
    }

    let mut items = ItemIndex::new();
    let mut drop_glue = DropGlueIndex::new();
    let mut vtables = VtableIndex::new();
    for &(name, item) in &candidates {
        insert_item_index_entry(
            name,
            item,
            &core_crate_ids,
            &mut items,
            &mut drop_glue,
            &mut vtables,
        );
    }

    let mut needs = BodyIndexNeeds::default();
    for name in work_names {
        let Some(item) = table.get(name) else {
            continue;
        };
        if let Some(body) = item.jir.body() {
            collect_body_item_ids_and_needs(body, item.jir.interns(), &mut needs);
        }
    }
    for &(_, item) in &candidates {
        if let Some(body) = item.jir.body() {
            if body.is_vtable() {
                collect_body_item_ids_and_needs(body, item.jir.interns(), &mut needs);
            }
        }
    }

    for &link_name in &needs.direct_link_names {
        if let Some((k, item)) = table.get_key_value(link_name) {
            if seen_candidates.insert(k) {
                insert_item_index_entry(
                    k,
                    item,
                    &core_crate_ids,
                    &mut items,
                    &mut drop_glue,
                    &mut vtables,
                );
            }
        }
    }

    // Fail-closed fallback: scan `table` only for any referenced `ItemId` still absent from
    // `items` (e.g. a closure `ItemId` or an item missing from `item.refs`).
    let missing_ids: HashSet<mires_object::jir::semantic::ItemId> = needs
        .item_ids
        .into_iter()
        .filter(|id| !items.contains_key(id))
        .collect();
    if !missing_ids.is_empty() {
        for (name, item) in table {
            let Some(id) = item.jir.summary().and_then(|s| s.key.item) else {
                continue;
            };
            if missing_ids.contains(&id) {
                insert_item_index_entry(
                    name,
                    item,
                    &core_crate_ids,
                    &mut items,
                    &mut drop_glue,
                    &mut vtables,
                );
            }
        }
    }

    if items.is_empty() {
        for (name, item) in table {
            if item.jir.summary().and_then(|s| s.key.item).is_some() {
                insert_item_index_entry(
                    name,
                    item,
                    &core_crate_ids,
                    &mut items,
                    &mut drop_glue,
                    &mut vtables,
                );
                break;
            }
        }
    }

    let vec_oob_asserts = collect_vec_oob_asserts(table, candidates.iter().map(|&(_, item)| item));

    ScopedIndexes {
        items,
        drop_glue,
        vtables,
        vec_oob_asserts,
        core_crate_ids,
        needs_vtable: needs.needs_vtable,
        needs_drop_glue: needs.needs_drop_glue,
    }
}

pub(super) fn collect_decoded_drop_glues_into(
    table: &BTreeMap<JsName, LinkItem>,
    drop_glue: &mut DropGlueIndex,
) {
    for (name, item) in table {
        if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
            drop_glue.insert(ty, name.as_str().to_owned());
        }
    }
}

pub(super) fn collect_decoded_vtables_into(
    table: &BTreeMap<JsName, LinkItem>,
    vtables: &mut VtableIndex,
) {
    for (name, item) in table {
        if let Some(vtable) = item.jir.body().and_then(crate::jir::Body::as_vtable) {
            vtables.insert(
                (vtable.concrete, vtable.trait_ref),
                name.as_str().to_owned(),
            );
        }
    }
}

pub(super) fn populate_dev_vtables_and_drop_glues(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    needs_vtable: bool,
    needs_drop_glue: bool,
    vtables: &mut VtableIndex,
    drop_glue: &mut DropGlueIndex,
) {
    if !needs_vtable && !needs_drop_glue {
        return;
    }
    let mut thin_vtables: Vec<(
        (
            mires_object::jir::types::TypeId,
            Option<mires_object::jir::semantic::DefinitionId>,
        ),
        &JsName,
    )> = Vec::new();
    let mut thin_drop_glues: Vec<(mires_object::jir::types::TypeId, &JsName)> = Vec::new();
    for (name, item) in table {
        if needs_vtable {
            if let Some(vtable) = item.jir.body().and_then(crate::jir::Body::as_vtable) {
                vtables.insert(
                    (vtable.concrete, vtable.trait_ref),
                    name.as_str().to_owned(),
                );
            } else if item.kind == ItemKind::Vtable {
                if let Some(vfact) = item
                    .jir
                    .summary()
                    .and_then(|s| s.thin())
                    .and_then(|t| t.as_vtable())
                {
                    if live.contains(name) {
                        thin_vtables.push(((vfact.concrete, vfact.trait_ref), name));
                    }
                }
            }
        }
        if needs_drop_glue {
            if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
                drop_glue.insert(ty, name.as_str().to_owned());
            } else if let Some(ty) = item
                .jir
                .summary()
                .and_then(|s| s.thin())
                .and_then(|t| t.drop_glue_ty())
            {
                if live.contains(name) {
                    thin_drop_glues.push((ty, name));
                }
            }
        }
    }
    for (key, name) in thin_vtables {
        vtables
            .entry(key)
            .or_insert_with(|| name.as_str().to_owned());
    }
    for (ty, name) in thin_drop_glues {
        drop_glue
            .entry(ty)
            .or_insert_with(|| name.as_str().to_owned());
    }
}

pub(super) fn build_thin_lto_indexes(
    input: crate::link::thin_lto::stage2::ThinLtoIndexInput<'_>,
) -> (ItemIndex, DropGlueIndex, VtableIndex, VecOobAssertIndex) {
    let crate::link::thin_lto::stage2::ThinLtoIndexInput {
        table,
        work_names,
        cha_vtable_names,
        summary_vtables,
        summary_drop_glues,
        any_missing_summary,
    } = input;

    if use_scoped_indexes(table.len(), work_names.len()) {
        let mut scoped = build_scoped_indexes_inner(table, work_names, Some(cha_vtable_names));
        if scoped.needs_drop_glue {
            if any_missing_summary {
                collect_decoded_drop_glues_into(table, &mut scoped.drop_glue);
            }
            for (&ty, name) in summary_drop_glues {
                scoped
                    .drop_glue
                    .entry(ty)
                    .or_insert_with(|| name.as_str().to_owned());
            }
        }
        if scoped.needs_vtable {
            if any_missing_summary {
                collect_decoded_vtables_into(table, &mut scoped.vtables);
            }
            for (&key, name) in summary_vtables {
                scoped
                    .vtables
                    .entry(key)
                    .or_insert_with(|| name.as_str().to_owned());
            }
        }
        return (
            scoped.items,
            scoped.drop_glue,
            scoped.vtables,
            scoped.vec_oob_asserts,
        );
    }

    let (items, mut drop_glue, mut vtables, vec_oob_asserts) = item_and_vtable_index_full(table);
    for (&ty, name) in summary_drop_glues {
        drop_glue
            .entry(ty)
            .or_insert_with(|| name.as_str().to_owned());
    }
    for (&key, name) in summary_vtables {
        vtables
            .entry(key)
            .or_insert_with(|| name.as_str().to_owned());
    }
    (items, drop_glue, vtables, vec_oob_asserts)
}

pub(super) fn build_scoped_indexes_for_dev(
    table: &BTreeMap<JsName, LinkItem>,
    live: &BTreeSet<JsName>,
    miss_offered: &[JsName],
) -> (
    ItemIndex,
    DropGlueIndex,
    VtableIndex,
    VecOobAssertIndex,
    BTreeSet<u64>,
) {
    if use_scoped_indexes(table.len(), miss_offered.len()) {
        let mut scoped = build_scoped_indexes_inner(table, miss_offered, None);
        populate_dev_vtables_and_drop_glues(
            table,
            live,
            scoped.needs_vtable,
            scoped.needs_drop_glue,
            &mut scoped.vtables,
            &mut scoped.drop_glue,
        );
        return (
            scoped.items,
            scoped.drop_glue,
            scoped.vtables,
            scoped.vec_oob_asserts,
            scoped.core_crate_ids,
        );
    }
    item_and_vtable_index_full_with_core(table)
}

pub(super) fn item_and_vtable_index_full_with_core(
    table: &BTreeMap<JsName, LinkItem>,
) -> (
    ItemIndex,
    DropGlueIndex,
    VtableIndex,
    VecOobAssertIndex,
    BTreeSet<u64>,
) {
    let n = table.len();
    let threads = crate::par::num_threads();
    if n > SCOPED_INDEX_MIN_TABLE && threads > 1 {
        let entries: Vec<(&JsName, &LinkItem)> = table.iter().collect();
        let core_crate_ids = discover_core_crate_ids_from_entries(&entries);
        let n_chunks = (threads * 4).clamp(1, n);
        let chunk_size = n.div_ceil(n_chunks).max(1);
        let ranges: Vec<std::ops::Range<usize>> = (0..n)
            .step_by(chunk_size)
            .map(|start| start..(start + chunk_size).min(n))
            .collect();
        let partials = crate::par::map(&ranges, |range| {
            let mut chunk_items = Vec::new();
            let mut chunk_drop_glue = Vec::new();
            let mut chunk_vtables = Vec::new();
            let mut chunk_vec_oob = Vec::new();
            for &(name, item) in &entries[range.clone()] {
                if let Some((id, entry)) = build_item_entry(name, item, &core_crate_ids) {
                    chunk_items.push((id, entry));
                }
                if let Some(BodySemantic::DropGlue { ty, .. }) = item.jir.semantic() {
                    chunk_drop_glue.push((ty, name.as_str().to_owned()));
                }
                if let Some(vtable) = item.jir.body().and_then(crate::jir::Body::as_vtable) {
                    chunk_vtables.push((
                        (vtable.concrete, vtable.trait_ref),
                        name.as_str().to_owned(),
                    ));
                }
                if let Some(BodySemantic::Standard(op)) = item.jir.semantic() {
                    if is_vec_oob_assert_op(op) {
                        if let Some(vec_id) = item.jir.summary().and_then(|s| s.key.item) {
                            if let Some(assert_id) =
                                discover_vec_oob_assert_for_item(table, item, op)
                            {
                                chunk_vec_oob.push((vec_id, assert_id));
                            }
                        }
                    }
                }
            }
            (chunk_items, chunk_drop_glue, chunk_vtables, chunk_vec_oob)
        });
        let mut items = ItemIndex::new();
        let mut drop_glue = DropGlueIndex::new();
        let mut vtables = VtableIndex::new();
        let mut vec_oob_asserts = VecOobAssertIndex::new();
        for (chunk_items, chunk_drop_glue, chunk_vtables, chunk_vec_oob) in partials {
            for (id, entry) in chunk_items {
                items.insert(id, entry);
            }
            for (ty, name) in chunk_drop_glue {
                drop_glue.insert(ty, name);
            }
            for (key, name) in chunk_vtables {
                vtables.insert(key, name);
            }
            for (vec_id, assert_id) in chunk_vec_oob {
                vec_oob_asserts.insert(vec_id, assert_id);
            }
        }
        return (items, drop_glue, vtables, vec_oob_asserts, core_crate_ids);
    }

    let core_crate_ids = discover_core_crate_ids_full(table);
    let mut items = ItemIndex::new();
    let mut drop_glue = DropGlueIndex::new();
    let mut vtables = VtableIndex::new();
    for (name, item) in table {
        insert_item_index_entry(
            name,
            item,
            &core_crate_ids,
            &mut items,
            &mut drop_glue,
            &mut vtables,
        );
    }
    let vec_oob_asserts = collect_vec_oob_asserts(table, table.values());
    (items, drop_glue, vtables, vec_oob_asserts, core_crate_ids)
}

pub(super) fn item_and_vtable_index_full(
    table: &BTreeMap<JsName, LinkItem>,
) -> (ItemIndex, DropGlueIndex, VtableIndex, VecOobAssertIndex) {
    let (items, drop_glue, vtables, vec_oob_asserts, _) =
        item_and_vtable_index_full_with_core(table);
    (items, drop_glue, vtables, vec_oob_asserts)
}

/// Every item of the program by its [`crate::jir::ItemId`], with the JavaScript name and parameter
/// shape a host lowering needs to spell a call to it.
///
/// The index is built once per lane pass, before any item is replaced, for the same reason
/// `defined` is: the loop holds `&mut` on one item of the same table.
#[cfg(test)]
pub(super) fn item_index(table: &BTreeMap<JsName, LinkItem>) -> (ItemIndex, DropGlueIndex) {
    let (items, drop_glue, _, _, _) = item_and_vtable_index_full_with_core(table);
    (items, drop_glue)
}

/// Every vtable item of the program by the `(concrete type, principal trait)` pair it is the
/// vtable of, which is what an unsizing coercion to `dyn` names (`lower/js/unsize.rs`).
///
/// Built the same way and for the same reason as [`item_index`]: the vtable item itself is the
/// authoritative mapping from `(concrete type, principal trait)` to its linked JS name.
#[cfg(test)]
pub(super) fn vtable_index(table: &BTreeMap<JsName, LinkItem>) -> VtableIndex {
    let mut index = VtableIndex::new();
    collect_decoded_vtables_into(table, &mut index);
    index
}
