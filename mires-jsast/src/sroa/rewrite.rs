//! Applies scalar-replacement splits to JS AST declarations, expressions, and assignments.

use std::collections::BTreeSet;

use crate::jsast::{
    self, walk_assign_target_mut, walk_expr_mut, walk_stmt_mut, ArgOrElem, AssignTarget, BinOp,
    Expr, Stmt, VisitMut,
};

use super::analyze::{
    collect_borrowed_identifiers, collect_stmts_with_try_opaque, const_array_index,
    declared_local_names, match_typed_array_new, pointer_eq_args, split_shapes, unwrap_seq_tail,
    LocalIndex, LocalUse, OwnedStrMap, RawShape, TryCatchOpaqueCache, TypedArrayElem,
};
use super::{is_split_literal_rhs, SnapshotSink};

pub(super) struct SplitOutcome {
    pub(super) changed: bool,
    pub(super) may_split_again: bool,
}

impl SplitOutcome {
    pub(super) const UNCHANGED: Self = Self {
        changed: false,
        may_split_again: false,
    };
}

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
        &mut try_cache,
        &mut SnapshotSink::Skip,
    );
    decl
}

pub(super) fn split_locals_in_place(
    decl: &mut Stmt,
    allow_extended: bool,
    max_lanes: Option<usize>,
    try_cache: &mut TryCatchOpaqueCache,
    snapshot: &mut SnapshotSink,
) -> SplitOutcome {
    let Stmt::FunctionDecl { name, params, body } = decl else {
        return SplitOutcome::UNCHANGED;
    };
    let (split, had_unsplit_literal) = {
        let mut local_names = declared_local_names(body);
        if !params.is_empty() {
            local_names.retain(|local| !params.iter().any(|p| p == local));
        }
        if local_names.is_empty() {
            return SplitOutcome::UNCHANGED;
        }
        let index = LocalIndex::from_unsorted(local_names);
        let mut uses: Vec<LocalUse<'_>> = (0..index.len()).map(|_| LocalUse::default()).collect();
        collect_stmts_with_try_opaque(params, body, &index, &mut uses, try_cache.get(body));

        let shapes = split_shapes(body, &index, &uses, allow_extended);
        let shape_allowed = |shape: &RawShape<'_>| {
            !shape.is_empty() && max_lanes.is_none_or(|limit| shape.lane_count() <= limit)
        };
        if !shapes
            .iter()
            .any(|opt| opt.as_ref().is_some_and(shape_allowed))
        {
            return SplitOutcome::UNCHANGED;
        }
        let existing_idents = collect_borrowed_identifiers(body, params);
        let mut minted: BTreeSet<String> = BTreeSet::new();
        let mut entries: Vec<(String, SplitShape)> = Vec::new();
        let mut had_unsplit_literal = false;
        for (id, shape_opt) in shapes.into_iter().enumerate() {
            let Some(shape) = shape_opt.filter(shape_allowed) else {
                if uses[id].has_literal_writes() {
                    had_unsplit_literal = true;
                }
                continue;
            };
            let local = index.name(id as u32);
            match shape {
                RawShape::Object(fields) => {
                    let names = fields
                        .iter()
                        .map(|&field| {
                            let mut candidate = format!("{local}${field}");
                            while existing_idents.contains(&candidate)
                                || minted.contains(&candidate)
                            {
                                candidate.push('$');
                            }
                            minted.insert(candidate.clone());
                            (field.to_owned(), candidate)
                        })
                        .collect();
                    entries.push((local.to_owned(), SplitShape::Object(names)));
                }
                RawShape::Array(len) => {
                    let names = (0..len)
                        .map(|idx| {
                            let mut candidate = format!("{local}${idx}");
                            while existing_idents.contains(&candidate)
                                || minted.contains(&candidate)
                            {
                                candidate.push('$');
                            }
                            minted.insert(candidate.clone());
                            candidate
                        })
                        .collect();
                    entries.push((local.to_owned(), SplitShape::Array(names)));
                }
                RawShape::TypedArray { elem, len } => {
                    let names = (0..len)
                        .map(|idx| {
                            let mut candidate = format!("{local}${idx}");
                            while existing_idents.contains(&candidate)
                                || minted.contains(&candidate)
                            {
                                candidate.push('$');
                            }
                            minted.insert(candidate.clone());
                            candidate
                        })
                        .collect();
                    entries.push((
                        local.to_owned(),
                        SplitShape::TypedArray {
                            scalars: names,
                            elem,
                        },
                    ));
                }
            }
        }
        (OwnedStrMap::from_entries(entries), had_unsplit_literal)
    };
    if split.is_empty() {
        return SplitOutcome::UNCHANGED;
    }
    snapshot.capture_fn(name, params, body);

    let mut applier = SplitApplier {
        split: &split,
        exposed_literal: false,
    };
    applier.visit_stmts_mut(body);
    SplitOutcome {
        changed: true,
        may_split_again: had_unsplit_literal || applier.exposed_literal,
    }
}

enum SplitShape {
    Object(Vec<(String, String)>),
    Array(Vec<String>),
    TypedArray {
        scalars: Vec<String>,
        elem: TypedArrayElem,
    },
}

impl SplitShape {
    fn scalar_decls(&self) -> Vec<(String, Option<Expr>)> {
        match self {
            Self::Object(fields) => fields
                .iter()
                .map(|(_, scalar)| (scalar.clone(), None))
                .collect(),
            Self::Array(scalars) | Self::TypedArray { scalars, .. } => scalars
                .iter()
                .map(|scalar| (scalar.clone(), None))
                .collect(),
        }
    }
}

type Split = OwnedStrMap<SplitShape>;

struct SplitApplier<'a> {
    split: &'a Split,
    exposed_literal: bool,
}

impl SplitApplier<'_> {
    fn apply_expr_in_place(&mut self, expr: &mut Expr) {
        self.visit_expr_mut(expr);
    }

    /// Rewrites `local = { ... }`, `local = [...]`, and `local = other` as lane assignments,
    /// moving literal sub-expressions out of `value` without cloning.
    fn split_assignment(&mut self, target: &AssignTarget, value: &mut Expr) -> Option<Expr> {
        let AssignTarget::Ident(name) = target else {
            return None;
        };
        let shape = self.split.get(name)?;
        let (prefix_ref, tail_ref) = unwrap_seq_tail(value);
        let matches_shape = match (shape, tail_ref) {
            (SplitShape::Object(_), Expr::Object(_)) => true,
            (SplitShape::Object(_), Expr::Ident(_)) => prefix_ref.is_empty(),
            (SplitShape::Array(_), Expr::Array(_)) => true,
            (SplitShape::Array(_), Expr::Ident(_)) => prefix_ref.is_empty(),
            (SplitShape::TypedArray { elem, .. }, Expr::New(..)) => {
                match_typed_array_new(tail_ref).is_some_and(|(e, _)| e == *elem)
            }
            (SplitShape::TypedArray { .. }, Expr::Ident(_)) => prefix_ref.is_empty(),
            _ => false,
        };
        if !matches_shape {
            return None;
        }
        let owned_value = std::mem::replace(value, Expr::Undefined);
        let (prefix, owned_tail) = match owned_value {
            Expr::Seq(mut items) if items.len() >= 2 => {
                let tail = items.pop().expect("len >= 2");
                (items, tail)
            }
            other => (Vec::new(), other),
        };
        let mut writes = Vec::with_capacity(prefix.len() + 4);
        for mut pre in prefix {
            self.apply_expr_in_place(&mut pre);
            writes.push(pre);
        }
        let note_exposed = |exposed: &mut bool, expr: &Expr| {
            if !*exposed {
                let (_, tail) = unwrap_seq_tail(expr);
                if is_split_literal_rhs(expr) || match_typed_array_new(tail).is_some() {
                    *exposed = true;
                }
            }
        };
        match (shape, owned_tail) {
            (SplitShape::Object(fields), Expr::Object(entries)) => {
                writes.reserve(fields.len());
                let mut written_mask: u64 = 0;
                for (key, mut entry_val) in entries {
                    let (idx, scalar) = fields
                        .iter()
                        .enumerate()
                        .find(|(_, (field, _))| *field == key.as_str())
                        .map(|(i, (_, scalar))| (i, scalar))
                        .expect("every written field was included in the split shape");
                    if idx < 64 {
                        written_mask |= 1u64 << idx;
                    }
                    self.apply_expr_in_place(&mut entry_val);
                    note_exposed(&mut self.exposed_literal, &entry_val);
                    writes.push(jsast::assign(
                        AssignTarget::ident(scalar.clone()),
                        entry_val,
                    ));
                }
                if fields.len() <= 64 {
                    for (idx, (_, scalar)) in fields.iter().enumerate() {
                        if (written_mask & (1u64 << idx)) == 0 {
                            writes.push(jsast::assign(
                                AssignTarget::ident(scalar.clone()),
                                jsast::undefined(),
                            ));
                        }
                    }
                } else {
                    for (_, scalar) in fields {
                        let already = writes.iter().any(
                            |w| matches!(w, Expr::Assign(AssignTarget::Ident(n), _) if n == scalar),
                        );
                        if !already {
                            writes.push(jsast::assign(
                                AssignTarget::ident(scalar.clone()),
                                jsast::undefined(),
                            ));
                        }
                    }
                }
            }
            (SplitShape::Object(fields), Expr::Ident(source)) => {
                writes.reserve(fields.len());
                let source_is_split =
                    matches!(self.split.get(&source), Some(SplitShape::Object(_)));
                for (field, scalar) in fields {
                    let rhs = if source_is_split {
                        split_field_expr(&source, field, self.split)
                    } else {
                        jsast::member(jsast::id(source.clone()), field.clone())
                    };
                    writes.push(jsast::assign(AssignTarget::ident(scalar.clone()), rhs));
                }
            }
            (SplitShape::Array(scalars), Expr::Array(elems)) => {
                debug_assert_eq!(scalars.len(), elems.len());
                writes.reserve(scalars.len());
                for (scalar, elem) in scalars.iter().zip(elems) {
                    let (ArgOrElem::Value(mut elem_expr) | ArgOrElem::Spread(mut elem_expr)) = elem;
                    self.apply_expr_in_place(&mut elem_expr);
                    note_exposed(&mut self.exposed_literal, &elem_expr);
                    writes.push(jsast::assign(
                        AssignTarget::ident(scalar.clone()),
                        elem_expr,
                    ));
                }
            }
            (SplitShape::Array(scalars), Expr::Ident(source)) => {
                writes.reserve(scalars.len());
                let src_scalars = match self.split.get(&source) {
                    Some(SplitShape::Array(s)) => Some(s),
                    _ => None,
                };
                for (idx, scalar) in scalars.iter().enumerate() {
                    let rhs = match src_scalars {
                        Some(src) => jsast::id(src[idx].clone()),
                        None => jsast::index(jsast::id(source.clone()), jsast::num(idx as f64)),
                    };
                    writes.push(jsast::assign(AssignTarget::ident(scalar.clone()), rhs));
                }
            }
            (SplitShape::TypedArray { scalars, elem }, Expr::New(_, mut args)) => {
                writes.reserve(scalars.len());
                match args.pop() {
                    Some(ArgOrElem::Value(Expr::Array(elems))) => {
                        debug_assert_eq!(scalars.len(), elems.len());
                        for (scalar, item) in scalars.iter().zip(elems) {
                            let (ArgOrElem::Value(mut elem_expr)
                            | ArgOrElem::Spread(mut elem_expr)) = item;
                            self.apply_expr_in_place(&mut elem_expr);
                            writes.push(jsast::assign(
                                AssignTarget::ident(scalar.clone()),
                                elem.coerce(elem_expr),
                            ));
                        }
                    }
                    Some(ArgOrElem::Value(Expr::Num(_))) => {
                        for scalar in scalars {
                            writes.push(jsast::assign(
                                AssignTarget::ident(scalar.clone()),
                                jsast::num(0.0),
                            ));
                        }
                    }
                    _ => unreachable!("match_typed_array_new checked above"),
                }
            }
            (SplitShape::TypedArray { scalars, elem }, Expr::Ident(source)) => {
                writes.reserve(scalars.len());
                let src_scalars = match self.split.get(&source) {
                    Some(SplitShape::TypedArray { scalars: s, .. }) => Some(s),
                    _ => None,
                };
                for (idx, scalar) in scalars.iter().enumerate() {
                    let rhs = match src_scalars {
                        Some(src) => jsast::id(src[idx].clone()),
                        None => elem.coerce(jsast::index(
                            jsast::id(source.clone()),
                            jsast::num(idx as f64),
                        )),
                    };
                    writes.push(jsast::assign(AssignTarget::ident(scalar.clone()), rhs));
                }
            }
            _ => unreachable!("matches_shape checked above"),
        }
        if writes.len() == 1 {
            Some(writes.pop().expect("single lane write"))
        } else {
            Some(Expr::Seq(writes))
        }
    }
}

impl VisitMut for SplitApplier<'_> {
    fn visit_stmt_mut(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::Let(name, _) => {
                if let Some(shape) = self.split.get(name) {
                    *stmt = Stmt::Lets(shape.scalar_decls());
                } else {
                    walk_stmt_mut(self, stmt);
                }
            }
            Stmt::Lets(declarations) => {
                let mut expanded = Vec::with_capacity(declarations.len());
                for (name, init) in std::mem::take(declarations) {
                    if let Some(shape) = self.split.get(&name) {
                        expanded.extend(shape.scalar_decls());
                    } else {
                        let init = init.map(|mut init| {
                            self.visit_expr_mut(&mut init);
                            init
                        });
                        expanded.push((name, init));
                    }
                }
                *declarations = expanded;
            }
            _ => walk_stmt_mut(self, stmt),
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Member(obj, key) => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(SplitShape::Object(fields)) = self.split.get(name) {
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
                    if let Some(
                        SplitShape::Array(scalars) | SplitShape::TypedArray { scalars, .. },
                    ) = self.split.get(name)
                    {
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
                    if matches!(self.split.get(left), Some(SplitShape::Object(_)))
                        && matches!(self.split.get(right), Some(SplitShape::Object(_)))
                    {
                        *expr = [crate::ptr::BUF, crate::ptr::OFF, crate::ptr::SCALE]
                            .into_iter()
                            .map(|field| {
                                jsast::binary(
                                    BinOp::StrictEq,
                                    split_field_expr(left, field, self.split),
                                    split_field_expr(right, field, self.split),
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
                if let Some(writes) = self.split_assignment(target, value) {
                    *expr = writes;
                    return;
                }
                if let AssignTarget::Index(obj, idx) = target {
                    if let Expr::Ident(name) = obj.as_ref() {
                        if let Some(SplitShape::TypedArray { scalars, elem }) = self.split.get(name)
                        {
                            let k = const_array_index(idx)
                                .expect("every array index write was validated in split_shapes");
                            let scalar = scalars[k].clone();
                            let elem = *elem;
                            self.visit_expr_mut(value);
                            let owned = std::mem::replace(value.as_mut(), Expr::Undefined);
                            *target = AssignTarget::ident(scalar);
                            *value.as_mut() = elem.coerce(owned);
                            return;
                        }
                    }
                }
                walk_expr_mut(self, expr);
            }
            _ => walk_expr_mut(self, expr),
        }
    }

    fn visit_assign_target_mut(&mut self, target: &mut AssignTarget) {
        match target {
            AssignTarget::Member {
                object: obj,
                prop: key,
            } => {
                if let Expr::Ident(name) = obj.as_ref() {
                    if let Some(SplitShape::Object(fields)) = self.split.get(name) {
                        let scalar = fields
                            .iter()
                            .find(|(field, _)| *field == key.as_str())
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
                    if let Some(SplitShape::Array(scalars)) = self.split.get(name) {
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
