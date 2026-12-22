//! Internal enum `TAG` dense integer encoding and JIR boundary type walking.

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{ItemKind, JsName, LinkItem};
use crate::jir::interns::SigId;
use crate::jir::semantic::{CallSemantic, Callee, Terminator};
use crate::jir::types::{
    AdtKind, FieldDescriptor, FieldKey, NominalAbi, PinnedBoundary, TypeId, TypeKind, TypeWalk,
};
use crate::jir::{DefinitionId, Interns, ItemId};
use crate::jsast::{self, BinOp, Expr, Stmt, Visit, VisitMut};
use crate::ptr_key::{InternsKey, TypeTableKey};

use super::exclusions::ProgramExclusions;
use super::{par_chunks, par_for_each_lowered_mut, HoistRow};

struct BoundaryWalkCtx<'a> {
    items_by_id: BTreeMap<ItemId, &'a LinkItem>,
    items_by_def: BTreeMap<DefinitionId, Vec<&'a LinkItem>>,
    visited_types: BTreeSet<(TypeTableKey<'a>, TypeId)>,
    visited_items: BTreeSet<JsName>,
    fields: BTreeSet<String>,
    variants: BTreeSet<String>,
}

impl<'a> BoundaryWalkCtx<'a> {
    fn new(table: &'a BTreeMap<JsName, LinkItem>) -> Self {
        let mut items_by_id = BTreeMap::new();
        let mut items_by_def: BTreeMap<DefinitionId, Vec<&'a LinkItem>> = BTreeMap::new();
        for item in table.values() {
            if let Some(id) = item
                .jir
                .summary()
                .and_then(|s| s.key.item)
                .or_else(|| item.jir.body_item_id())
            {
                items_by_id.entry(id).or_insert(item);
                items_by_def.entry(id.definition).or_default().push(item);
            }
        }
        Self {
            items_by_id,
            items_by_def,
            visited_types: BTreeSet::new(),
            visited_items: BTreeSet::new(),
            fields: BTreeSet::new(),
            variants: BTreeSet::new(),
        }
    }

    fn walk_item_signature(&mut self, item: &'a LinkItem) {
        if !self.visited_items.insert(item.name.clone()) {
            return;
        }
        let (Some(interns), Some(body_ref)) = (item.jir.interns(), item.jir.body_ref()) else {
            return;
        };
        if let Some(sig) = body_ref.fn_signature() {
            for &arg_ty in &sig.arguments {
                self.walk_type(arg_ty, interns);
            }
            self.walk_type(sig.result, interns);
        } else if let Some(static_body) = body_ref.as_static() {
            self.walk_type(static_body.ty, interns);
        } else if let Some(vtable) = body_ref.as_vtable() {
            self.walk_type(vtable.concrete, interns);
        }
    }

    fn walk_item_id(&mut self, id: ItemId) {
        if let Some(item) = self.items_by_id.get(&id).copied() {
            self.walk_item_signature(item);
        }
    }

    fn record_field_names(&mut self, fields: &[FieldDescriptor], interns: &'a Interns) {
        for f in fields {
            if let FieldKey::Name(id) = f.key {
                if let Some(name) = interns.str(id) {
                    self.fields.insert(name.to_owned());
                }
            }
        }
    }

    fn enqueue_sig(&self, sig: SigId, interns: &'a Interns, pending: &mut Vec<TypeId>) {
        if let Some(sig_desc) = interns.sigs.get(sig) {
            pending.extend(sig_desc.inputs.iter().copied());
            pending.push(sig_desc.output);
        }
    }

    fn walk_type(&mut self, root_ty: TypeId, interns: &'a Interns) {
        let table_key = TypeTableKey::of(&interns.types);
        let mut pending_types = vec![root_ty];
        let mut pending_items: Vec<&'a LinkItem> = Vec::new();
        while let Some(seed_ty) = pending_types.pop() {
            if self.visited_types.contains(&(table_key, seed_ty)) {
                continue;
            }
            interns
                .types
                .visit_types(seed_ty, TypeWalk::WithAdtArgs, &mut |cur| {
                    if !self.visited_types.insert((table_key, cur)) {
                        return;
                    }
                    let Some(desc) = interns.types.get(cur) else {
                        return;
                    };
                    match &desc.kind {
                        TypeKind::Adt { kind, .. } => match kind {
                            AdtKind::Struct { fields, .. } | AdtKind::Union { fields, .. } => {
                                self.record_field_names(fields.as_slice(), interns);
                            }
                            AdtKind::Enum { variants, .. } => {
                                for v in variants {
                                    if let Some(name) = interns.str(v.name) {
                                        self.variants.insert(name.to_owned());
                                    }
                                    self.record_field_names(v.fields.as_slice(), interns);
                                }
                            }
                            AdtKind::Opaque => {}
                        },
                        TypeKind::Coroutine(coro) => {
                            for saved in coro.saved_locals.iter() {
                                if let Some(name) = interns.str(saved.key) {
                                    self.fields.insert(name.to_owned());
                                }
                            }
                        }
                        TypeKind::FnPtr { sig } => {
                            self.enqueue_sig(*sig, interns, &mut pending_types);
                        }
                        TypeKind::FnDef { sig, instance, .. } => {
                            self.enqueue_sig(*sig, interns, &mut pending_types);
                            if let Some(direct) = instance {
                                if let Some(item) = self.items_by_id.get(&direct.item).copied() {
                                    pending_items.push(item);
                                }
                            }
                        }
                        TypeKind::Closure {
                            def,
                            fn_pointer_shim,
                            ..
                        } => {
                            if let Some(shim) = fn_pointer_shim {
                                if let Some(item) = self.items_by_id.get(&shim.item).copied() {
                                    pending_items.push(item);
                                }
                            }
                            let exact = ItemId {
                                definition: *def,
                                instantiation: cur.0,
                            };
                            if let Some(item) = self.items_by_id.get(&exact).copied() {
                                pending_items.push(item);
                            } else if let Some(defs) = self.items_by_def.get(def) {
                                pending_items.extend(defs.iter().copied());
                            }
                        }
                        TypeKind::CoroutineClosure { def, .. } => {
                            if let Some(defs) = self.items_by_def.get(def) {
                                pending_items.extend(defs.iter().copied());
                            }
                        }
                        _ => {}
                    }
                });
        }
        for item in pending_items {
            self.walk_item_signature(item);
        }
    }
}

/// Walks JIR boundary types (exports, imports, `.d.ts` items, non-lowered items, host/foreign/raw
/// calls, and pinned/C-ABI types) and returns `(boundary_fields, boundary_variants)`.
pub(super) fn collect_boundary_exclusions(
    table: &BTreeMap<JsName, LinkItem>,
    lowered_ok: &BTreeSet<&JsName>,
    lowered_dts: &BTreeSet<&JsName>,
    live: &BTreeSet<JsName>,
) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut ctx = BoundaryWalkCtx::new(table);
    let lowered_ok_str: BTreeSet<&str> = lowered_ok.iter().map(|n| n.as_str()).collect();
    let mut seen_interns: BTreeSet<InternsKey<'_>> = BTreeSet::new();

    for item in table.values() {
        if !live.contains(&item.name) {
            continue;
        }
        let Some(interns) = item.jir.interns() else {
            continue;
        };
        if seen_interns.insert(InternsKey::of(interns)) {
            for desc in interns.types.iter() {
                if desc.boundary() != PinnedBoundary::None || desc.abi() == NominalAbi::C {
                    ctx.walk_type(desc.id, interns);
                }
            }
        }
        let Some(body_ref) = item.jir.body_ref() else {
            continue;
        };
        if item.linkage.is_exported()
            || item.kind == ItemKind::Import
            || item.dts.is_some()
            || lowered_dts.contains(&item.name)
            || !lowered_ok.contains(&item.name)
        {
            ctx.walk_item_signature(item);
        }
        match body_ref {
            crate::item::BodyRef::EvictedFn(header) => {
                for &ty in &header.boundary_call_tys {
                    ctx.walk_type(ty, interns);
                }
                for &helper_id in &header.boundary_host_helpers {
                    ctx.walk_item_id(helper_id);
                }
            }
            crate::item::BodyRef::Decoded(body) => {
                for block in body.function_blocks() {
                    let Terminator::Call(call) = &block.terminator else {
                        continue;
                    };
                    let is_boundary_call =
                        matches!(
                            call.semantic,
                            CallSemantic::Host(_) | CallSemantic::RawParts
                        ) || (matches!(
                            call.callee,
                            Callee::Foreign { .. } | Callee::Runtime { .. }
                        ) && !crate::plan::enum_repr::is_representation_opaque_runtime(
                            &call.callee,
                            interns,
                        )) || match &call.callee {
                            Callee::Direct(target) => {
                                let target_name = ctx
                                    .items_by_id
                                    .get(&target.item)
                                    .map(|it| it.name.as_str())
                                    .or_else(|| interns.str(target.link_name));
                                !target_name.is_some_and(|n| lowered_ok_str.contains(n))
                            }
                            _ => false,
                        };
                    if !is_boundary_call {
                        continue;
                    }
                    for arg in &call.arguments {
                        ctx.walk_type(arg.ty, interns);
                    }
                    ctx.walk_type(call.destination.ty, interns);
                    if let Some(host) = call.semantic.host_payload() {
                        for (_, helper) in host.helpers() {
                            ctx.walk_item_id(helper.item);
                        }
                    }
                }
            }
        }
    }

    (ctx.fields, ctx.variants)
}

struct TagScanner {
    candidates: BTreeSet<String>,
    bad: BTreeSet<String>,
}

impl Visit for TagScanner {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        if let Stmt::Switch(Expr::Member(obj, prop), cases) = stmt {
            if prop == "TAG" {
                self.visit_expr(obj);
                for c in cases {
                    for t in c.tests() {
                        if let Expr::Str(s) = t {
                            self.candidates.insert(s.clone());
                        } else {
                            self.visit_expr(t);
                        }
                    }
                    self.visit_stmts(c.body());
                }
                return;
            }
        }
        jsast::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Str(s) => {
                self.bad.insert(s.clone());
            }
            Expr::Object(entries) => {
                for (k, val) in entries {
                    if k == "TAG" {
                        if let Expr::Str(s) = val {
                            self.candidates.insert(s.clone());
                            continue;
                        }
                    }
                    self.visit_expr(val);
                }
            }
            Expr::Assign(lhs, rhs) => {
                if let (
                    jsast::AssignTarget::Member {
                        object: obj,
                        prop: k,
                    },
                    Expr::Str(s),
                ) = (lhs, rhs.as_ref())
                {
                    if k == "TAG" {
                        self.candidates.insert(s.clone());
                        self.visit_expr(obj);
                        return;
                    }
                }
                self.visit_assign_target(lhs);
                self.visit_expr(rhs);
            }
            Expr::Binary(BinOp::StrictEq | BinOp::StrictNe, l, r) => {
                if let Some((obj, tag)) = match_tag_eq(l, r) {
                    self.candidates.insert(tag.to_owned());
                    self.visit_expr(obj);
                    return;
                }
                self.visit_expr(l);
                self.visit_expr(r);
            }
            _ => jsast::walk_expr(self, expr),
        }
    }
}

struct TagRewriter<'a> {
    tag_map: &'a BTreeMap<String, usize>,
    changed: bool,
}

impl TagRewriter<'_> {
    fn rewrite_str_if_mapped(&mut self, expr: &mut Expr) {
        if let Expr::Str(s) = expr {
            if let Some(&id) = self.tag_map.get(s) {
                *expr = Expr::Num(id as f64);
                self.changed = true;
            }
        }
    }
}

impl VisitMut for TagRewriter<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        if let Stmt::Switch(Expr::Member(obj, prop), cases) = stmt {
            if prop == "TAG" {
                self.visit_expr_mut(obj);
                for c in cases {
                    for t in c.tests_mut() {
                        if matches!(t, Expr::Str(_)) {
                            self.rewrite_str_if_mapped(t);
                        } else {
                            self.visit_expr_mut(t);
                        }
                    }
                    self.visit_stmts_mut(c.body_mut());
                }
                return;
            }
        }
        jsast::walk_stmt_mut(self, stmt);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Object(entries) => {
                for (k, val) in entries {
                    if k == "TAG" && matches!(val, Expr::Str(_)) {
                        self.rewrite_str_if_mapped(val);
                    } else {
                        self.visit_expr_mut(val);
                    }
                }
            }
            Expr::Assign(lhs, rhs) => {
                if let jsast::AssignTarget::Member {
                    object: obj,
                    prop: k,
                } = lhs
                {
                    if k == "TAG" && matches!(rhs.as_ref(), Expr::Str(_)) {
                        self.rewrite_str_if_mapped(rhs);
                        self.visit_expr_mut(obj);
                        return;
                    }
                }
                self.visit_assign_target_mut(lhs);
                self.visit_expr_mut(rhs);
            }
            Expr::Binary(BinOp::StrictEq | BinOp::StrictNe, l, r) => {
                if let Some((obj, tag_expr)) = match_tag_eq_mut(l, r) {
                    self.rewrite_str_if_mapped(tag_expr);
                    self.visit_expr_mut(obj);
                    return;
                }
                self.visit_expr_mut(l);
                self.visit_expr_mut(r);
            }
            _ => jsast::walk_expr_mut(self, expr),
        }
    }
}

fn match_tag_eq<'a>(l: &'a Expr, r: &'a Expr) -> Option<(&'a Expr, &'a str)> {
    match (l, r) {
        (Expr::Member(obj, k), Expr::Str(s)) | (Expr::Str(s), Expr::Member(obj, k))
            if k == "TAG" =>
        {
            Some((obj.as_ref(), s.as_str()))
        }
        _ => None,
    }
}

fn match_tag_eq_mut<'a>(l: &'a mut Expr, r: &'a mut Expr) -> Option<(&'a mut Expr, &'a mut Expr)> {
    if matches!(l, Expr::Member(_, k) if k == "TAG") && matches!(r, Expr::Str(_)) {
        if let Expr::Member(obj, _) = l {
            return Some((obj.as_mut(), r));
        }
    }
    if matches!(r, Expr::Member(_, k) if k == "TAG") && matches!(l, Expr::Str(_)) {
        if let Expr::Member(obj, _) = r {
            return Some((obj.as_mut(), l));
        }
    }
    None
}

pub(super) fn encode_internal_tags<R: HoistRow>(lowered: &mut [R], exclusions: &ProgramExclusions) {
    let mut candidates: BTreeSet<String> = BTreeSet::new();
    let mut bad: BTreeSet<String> = BTreeSet::new();
    for s in ["Ok", "Err", "Ready", "Pending", ""] {
        bad.insert(s.to_owned());
    }
    bad.extend(exclusions.raw_tokens.iter().cloned());
    bad.extend(exclusions.raw_strings.iter().cloned());
    bad.extend(exclusions.boundary_variants.iter().cloned());

    let chunks = par_chunks(lowered.len());
    let partials: Vec<TagScanner> = crate::par::map(&chunks, |range| {
        let mut scanner = TagScanner {
            candidates: BTreeSet::new(),
            bad: BTreeSet::new(),
        };
        for row in &lowered[range.clone()] {
            if let Some(item) = row.entry().item() {
                scanner.visit_stmt(item.decl);
            }
        }
        scanner
    });
    for part in partials {
        candidates.extend(part.candidates);
        bad.extend(part.bad);
    }

    let tag_map: BTreeMap<String, usize> = candidates
        .into_iter()
        .filter(|s| !bad.contains(s))
        .enumerate()
        .map(|(idx, s)| (s, idx))
        .collect();
    if tag_map.is_empty() {
        return;
    }

    par_for_each_lowered_mut(lowered, |item_name, mut item| {
        let changed = item.decl.edit_if_changed(|decl| {
            let mut rewriter = TagRewriter {
                tag_map: &tag_map,
                changed: false,
            };
            rewriter.visit_stmt_mut(decl);
            rewriter.changed
        });
        if changed {
            *item.refs = super::super::compile::refs_of(item.decl.as_stmt(), item_name);
        }
    });
}
