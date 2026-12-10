//! Applies scalar-replacement splits to JS AST declarations, expressions, and assignments.

use std::collections::BTreeMap;

use crate::jsast::{
    self, walk_assign_target_mut, walk_expr_mut, walk_stmt_mut, AssignTarget, BinOp, Expr, Stmt,
    VisitMut,
};

use super::analyze::{
    collect_stmts_with_try_opaque, const_array_index, declared_locals, identifiers,
    pointer_eq_args, split_shapes, LocalUse, RawShape, TryCatchOpaqueCache,
};
use super::SnapshotSink;

/// Splits a function's local aggregates into one local per field/element.
///
/// A local qualifies when every assignment to it is one object or fixed-length array literal
/// statement, all of those literals have a compatible shape, and every other mention of it is one
/// field/constant-index of that shape. Assigning the lanes one after another in literal order then
/// evaluates the same expressions in the same order and leaves the same values readable under the
/// same conditions, with no object or array built.
///
/// Only locals declared directly in the function body are considered, so a split never moves a
/// binding out of the block it belongs to.
#[cfg(test)]
pub(super) fn split_locals(mut decl: Stmt, allow_extended: bool) -> Stmt {
    let mut try_cache = TryCatchOpaqueCache::for_decl(&decl);
    split_locals_in_place(
        &mut decl,
        allow_extended,
        None,
        None,
        &mut try_cache,
        &mut SnapshotSink::Skip,
    );
    decl
}

pub(super) fn split_locals_in_place(
    decl: &mut Stmt,
    allow_extended: bool,
    max_lanes: Option<usize>,
    precomputed_shapes: Option<BTreeMap<String, RawShape>>,
    try_cache: &mut TryCatchOpaqueCache,
    snapshot: &mut SnapshotSink,
) -> bool {
    let Stmt::FunctionDecl { name, params, body } = decl else {
        return false;
    };
    let shapes = match precomputed_shapes {
        Some(shapes) => shapes,
        None => {
            let mut uses: BTreeMap<String, LocalUse> = declared_locals(body)
                .into_iter()
                .filter(|local| !params.contains(local))
                .map(|local| (local, LocalUse::default()))
                .collect();
            if uses.is_empty() {
                return false;
            }
            collect_stmts_with_try_opaque(body, &mut uses, try_cache.get(body));
            split_shapes(body, &uses, allow_extended)
        }
    };
    let shape_allowed = |shape: &RawShape| {
        !shape.is_empty() && max_lanes.is_none_or(|limit| shape.lane_count() <= limit)
    };
    if !shapes.values().any(shape_allowed) {
        return false;
    }
    let mut allocated = identifiers(body);
    allocated.extend(params.iter().cloned());
    let mut split: Split = BTreeMap::new();
    for (local, shape) in shapes {
        if !shape_allowed(&shape) {
            continue;
        }
        match shape {
            RawShape::Object(fields) => {
                let names = fields
                    .iter()
                    .map(|field| {
                        let mut candidate = format!("{local}${field}");
                        while allocated.contains(&candidate) {
                            candidate.push('$');
                        }
                        allocated.insert(candidate.clone());
                        (field.clone(), candidate)
                    })
                    .collect();
                split.insert(local, SplitShape::Object(names));
            }
            RawShape::Array(len) => {
                let names = (0..len)
                    .map(|idx| {
                        let mut candidate = format!("{local}${idx}");
                        while allocated.contains(&candidate) {
                            candidate.push('$');
                        }
                        allocated.insert(candidate.clone());
                        candidate
                    })
                    .collect();
                split.insert(local, SplitShape::Array(names));
            }
        }
    }
    if split.is_empty() {
        return false;
    }
    snapshot.capture_fn(name, params, body);

    SplitApplier(&split).visit_stmts_mut(body);
    true
}

enum SplitShape {
    Object(Vec<(String, String)>),
    Array(Vec<String>),
}

impl SplitShape {
    fn scalar_decls(&self) -> Vec<(String, Option<Expr>)> {
        match self {
            Self::Object(fields) => fields
                .iter()
                .map(|(_, scalar)| (scalar.clone(), None))
                .collect(),
            Self::Array(scalars) => scalars
                .iter()
                .map(|scalar| (scalar.clone(), None))
                .collect(),
        }
    }
}

type Split = BTreeMap<String, SplitShape>;

struct SplitApplier<'a>(&'a Split);

impl VisitMut for SplitApplier<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::Let(name, _) => {
                if let Some(shape) = self.0.get(name) {
                    *stmt = Stmt::Lets(shape.scalar_decls());
                } else {
                    walk_stmt_mut(self, stmt);
                }
            }
            Stmt::Lets(declarations) => {
                let expanded = std::mem::take(declarations)
                    .into_iter()
                    .flat_map(|(name, init)| match self.0.get(&name) {
                        Some(shape) => shape.scalar_decls(),
                        None => {
                            let init = init.map(|mut init| {
                                self.visit_expr_mut(&mut init);
                                init
                            });
                            vec![(name, init)]
                        }
                    })
                    .collect();
                *declarations = expanded;
            }
            _ => walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Member(obj, key) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(SplitShape::Object(fields)) = self.0.get(name) {
                        let scalar = fields
                            .iter()
                            .find(|(field, _)| *field == *key)
                            .map(|(_, scalar)| scalar.clone())
                            .expect("every field read was included in the split shape");
                        *expr = jsast::id(scalar);
                        return;
                    }
                }
                self.visit_expr_mut(obj);
            }
            Expr::Index(obj, idx) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(SplitShape::Array(scalars)) = self.0.get(name) {
                        let k = const_array_index(idx)
                            .expect("every array index read was validated in split_shapes");
                        *expr = jsast::id(scalars[k].clone());
                        return;
                    }
                }
                walk_expr_mut(self, expr);
            }
            Expr::Call(callee, args) => {
                if let Some((left, right)) = pointer_eq_args(callee, args) {
                    if matches!(self.0.get(left), Some(SplitShape::Object(_)))
                        && matches!(self.0.get(right), Some(SplitShape::Object(_)))
                    {
                        *expr = [crate::ptr::BUF, crate::ptr::OFF, crate::ptr::SCALE]
                            .into_iter()
                            .map(|field| {
                                jsast::binary(
                                    BinOp::StrictEq,
                                    split_field_expr(left, field, self.0),
                                    split_field_expr(right, field, self.0),
                                )
                            })
                            .reduce(|left, right| jsast::binary(BinOp::And, left, right))
                            .expect("pointer equality has fields");
                        return;
                    }
                }
                walk_expr_mut(self, expr);
            }
            Expr::Assign(target, value) => {
                if let Some(writes) = split_assignment(target, value, self.0) {
                    *expr = writes;
                    return;
                }
                walk_expr_mut(self, expr);
            }
            _ => walk_expr_mut(self, expr),
        }
    }

    fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
        match target {
            AssignTarget::Member(obj, key) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(SplitShape::Object(fields)) = self.0.get(name) {
                        let scalar = fields
                            .iter()
                            .find(|(field, _)| *field == *key)
                            .map(|(_, scalar)| scalar.clone())
                            .expect("every field read was included in the split shape");
                        *target = AssignTarget::ident(scalar);
                        return;
                    }
                }
                self.visit_expr_mut(obj);
            }
            AssignTarget::Index(obj, idx) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(SplitShape::Array(scalars)) = self.0.get(name) {
                        let k = const_array_index(idx)
                            .expect("every array index read was validated in split_shapes");
                        *target = AssignTarget::ident(scalars[k].clone());
                        return;
                    }
                }
                walk_assign_target_mut(self, target);
            }
            AssignTarget::Ident(_) => {}
        }
    }
}

fn apply_expr(mut expr: Expr, split: &Split) -> Expr {
    SplitApplier(split).visit_expr_mut(&mut expr);
    expr
}

/// One field lane of a split object local.
fn split_field_expr(name: &str, field: &str, split: &Split) -> Expr {
    match split.get(name) {
        Some(SplitShape::Object(fields)) => fields
            .iter()
            .find(|(candidate, _)| candidate == field)
            .map(|(_, scalar)| jsast::id(scalar.clone()))
            .unwrap_or_else(jsast::undefined),
        _ => jsast::undefined(),
    }
}

/// Rewrites `local = { ... }`, `local = [...]`, and `local = other` as lane assignments.
fn split_assignment(target: &AssignTarget, value: &Expr, split: &Split) -> Option<Expr> {
    let AssignTarget::Ident(name) = target else {
        return None;
    };
    let shape = split.get(name)?;
    let mut writes = Vec::new();
    match (shape, value) {
        (SplitShape::Object(fields), Expr::Object(entries)) => {
            for (key, value) in entries {
                let scalar = fields
                    .iter()
                    .find(|(field, _)| field == key)
                    .map(|(_, scalar)| scalar)
                    .expect("every written field was included in the split shape");
                writes.push(jsast::assign(
                    AssignTarget::ident(scalar.clone()),
                    apply_expr(value.clone(), split),
                ));
            }
            for (field, scalar) in fields {
                if !entries.iter().any(|(key, _)| key == field) {
                    writes.push(jsast::assign(
                        AssignTarget::ident(scalar.clone()),
                        jsast::undefined(),
                    ));
                }
            }
        }
        (SplitShape::Object(fields), Expr::Ident(source)) => {
            for (field, scalar) in fields {
                let value = if matches!(split.get(source), Some(SplitShape::Object(_))) {
                    split_field_expr(source, field, split)
                } else {
                    jsast::member(jsast::id(source.clone()), field.clone())
                };
                writes.push(jsast::assign(AssignTarget::ident(scalar.clone()), value));
            }
        }
        (SplitShape::Array(scalars), Expr::Array(elems)) => {
            debug_assert_eq!(scalars.len(), elems.len());
            for (scalar, elem) in scalars.iter().zip(elems) {
                writes.push(jsast::assign(
                    AssignTarget::ident(scalar.clone()),
                    apply_expr(elem.expr().clone(), split),
                ));
            }
        }
        (SplitShape::Array(scalars), Expr::Ident(source)) => {
            for (idx, scalar) in scalars.iter().enumerate() {
                let value = match split.get(source) {
                    Some(SplitShape::Array(src_scalars)) => jsast::id(src_scalars[idx].clone()),
                    _ => jsast::index(jsast::id(source.clone()), jsast::num(idx as f64)),
                };
                writes.push(jsast::assign(AssignTarget::ident(scalar.clone()), value));
            }
        }
        _ => return None,
    }
    if writes.len() == 1 {
        Some(writes.pop().expect("single lane write"))
    } else {
        Some(Expr::Seq(writes))
    }
}
