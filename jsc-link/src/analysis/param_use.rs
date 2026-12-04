//! Per parameter use summaries: *does this function only ever read and write the fields of that
//! argument?*
//!
//! The flat direct-call ABI ([`crate::plan::abi_flat`]) hands a callee the fields of an aggregate
//! argument instead of the aggregate, and rebuilds the aggregate in the callee's entry block for
//! the body to use. For a by-value argument that is always sound — Rust already gave the callee
//! its own copy — but it is only *worth* doing when the rebuilt aggregate then disappears, which
//! it does exactly when the body reads and writes fields and nothing else.
//!
//! For a `&T`/`&mut T` argument the same summary is a **correctness** condition. The rewrite
//! passes the pointee's fields by value and copies the changed ones back at every `Return`, so a
//! body that lets the pointer itself out — stores it, passes it to something that keeps it,
//! compares it — would observe the copy rather than the caller's storage. Every such use is an
//! escape here, and the parameter stays in the baseline shape.
//!
//! The rules are the ones the partial escape analysis uses on an object node
//! (`checkpoints/phase-3-briefs.md`, D4), narrowed to what reaches a parameter: an **object** is
//! the aggregate itself and whatever `Copy`/`Move` renames it to, a **view** is a pointer into it
//! (`BorrowView` with a `Deref`/`Field`/`Downcast` path, which is what `lower/ssa.rs` builds for
//! `self.field = v` on a `&mut self`), and every use this module does not name is an escape. The
//! one use that is neither is passing the parameter (or a reborrow of it) to another direct
//! callee: that is a *forward*, and whether it counts as field-only depends on whether that
//! callee's own parameter goes flat — a fixed point [`crate::plan::abi_flat`] runs, because only
//! it knows the whole program.

use std::collections::{BTreeMap, BTreeSet};

use crate::jir::repr::{Func, Op, OpKind, Proj, RBlockId, RTerm, Root, ValueId};
use crate::jir::semantic::{Callee, CastKind, DropGlue, ItemId, UnaryOp};
use crate::jir::types::TypeKind;
use crate::jir::TypeTable;
use crate::opt::candidates;

/// How one parameter is passed, which decides which rules apply to it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParamKind {
    /// The aggregate itself.
    ByValue,
    /// A reference to it.
    ByRef,
    /// A reference to a 1-lane Copy scalar (`&Scalar` / `&mut Scalar`).
    ByRefScalar,
    /// A mutable reference to a small tag-represented non-Drop enum (`&mut Enum`).
    ByRefEnum,
    /// A slice pointer carried as physical `buf`, `off`, and `len` lanes.
    Slice,
}

/// What one parameter's uses came to.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ParamUse {
    /// Whether a use this module does not recognize as a field access was found. A parameter that
    /// escapes is never flattened.
    pub escapes: bool,
    /// Whether the body ever *writes* a field of the parameter. A `&mut T` that is only read is a
    /// `&T` as far as the flat ABI is concerned: it needs no copy-back and no spill register.
    /// A forward counts as a write, because what the callee does with it is not this summary's
    /// to say.
    pub written: bool,
    /// Whether this body itself mutates the value. A pure direct-call forward sets `written`
    /// conservatively for reference copy-back, but tagged by-value lanes only need to reject an
    /// actual `SetField`, `SetDiscriminant`, or store through a view.
    pub mutated: bool,
    /// Local top-level field write bitmask (`bit i` = field `i` written) for `ParamKind::ByRef`,
    /// or `None` when all fields must conservatively be treated as written (whole-struct
    /// `StoreThrough`, `SetDiscriminant`, or field index >= 16). Excludes writes through
    /// `whole_forwards`, which `plan/abi_flat` propagates interprocedurally.
    pub written_fields: Option<u16>,
    /// Direct-call `(callee, parameter index)` forwards of the whole `ByRef` aggregate (`p` /
    /// `&*p` / `&mut *p`), distinct from subfield forwards (`&mut (*p).fi`) that only taint field
    /// `fi` in `written_fields`.
    pub whole_forwards: BTreeSet<(ItemId, usize)>,
    /// The `(callee, parameter index)` pairs the parameter flows into as a direct call argument.
    /// Field-only *if* those parameters are themselves flattened.
    pub forwards: BTreeSet<(ItemId, usize)>,
}

/// Summarizes each parameter of `func` named by `kinds`.
///
/// `kinds[i]` is `None` for a parameter that is not an aggregate candidate at all; its summary is
/// [`ParamUse::escapes`], because nothing may be done with it.
pub fn summarize(func: &Func, table: &TypeTable, kinds: &[Option<ParamKind>]) -> Vec<ParamUse> {
    let index = UseIndex::of(func);
    kinds
        .iter()
        .enumerate()
        .map(|(position, kind)| match (kind, func.params.get(position)) {
            (Some(kind), Some(param)) => summarize_one(func, table, &index, *param, *kind),
            _ => ParamUse {
                escapes: true,
                ..ParamUse::default()
            },
        })
        .collect()
}

/// Where each value is used: the ops that read it, escaping terminator uses, and non-entry
/// branch-edge target block parameters.
struct UseIndex {
    ops: BTreeMap<ValueId, Vec<(RBlockId, usize)>>,
    term_escapes: BTreeSet<ValueId>,
    edge_targets: BTreeMap<ValueId, Vec<ValueId>>,
}

impl UseIndex {
    fn of(func: &Func) -> UseIndex {
        let mut ops: BTreeMap<ValueId, Vec<(RBlockId, usize)>> = BTreeMap::new();
        let mut term_escapes = BTreeSet::new();
        let mut edge_targets: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
        for block in &func.blocks {
            for (position, op) in block.all_ops().enumerate() {
                for v in op.kind.uses() {
                    let sites = ops.entry(v).or_default();
                    if sites.last() != Some(&(block.id, position)) {
                        sites.push((block.id, position));
                    }
                }
            }
            match &block.term {
                RTerm::Return(Some(v)) | RTerm::Throw(Some(v)) => {
                    term_escapes.insert(*v);
                }
                RTerm::Switch { scrut, .. } => {
                    term_escapes.insert(*scrut);
                }
                _ => {}
            }
            for (target, args) in block.term.edges() {
                if target == RBlockId(0) {
                    term_escapes.extend(args.iter().copied());
                    continue;
                }
                let target_params = func
                    .blocks
                    .get(target)
                    .map(|b| b.params.as_slice())
                    .unwrap_or_default();
                for (pos, &arg) in args.iter().enumerate() {
                    if let Some(&param) = target_params.get(pos) {
                        edge_targets.entry(arg).or_default().push(param);
                    } else {
                        term_escapes.insert(arg);
                    }
                }
            }
        }
        UseIndex {
            ops,
            term_escapes,
            edge_targets,
        }
    }

    fn op<'a>(&self, func: &'a Func, site: (RBlockId, usize)) -> &'a Op {
        func.blocks[site.0]
            .op(site.1)
            .expect("UseIndex op index in bounds")
    }

    fn has_any_terminator_use(&self, v: ValueId) -> bool {
        self.term_escapes.contains(&v) || self.edge_targets.contains_key(&v)
    }
}

/// Which top-level slice of a `ByRef` aggregate a tracked object/view addresses.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ViewTarget {
    Whole,
    Field(u32),
}

impl ViewTarget {
    fn join(self, other: Self) -> Self {
        if self == other {
            self
        } else {
            Self::Whole
        }
    }
}

fn insert_target(map: &mut BTreeMap<ValueId, ViewTarget>, v: ValueId, target: ViewTarget) -> bool {
    match map.get_mut(&v) {
        Some(existing) => {
            let joined = existing.join(target);
            if *existing != joined {
                *existing = joined;
                true
            } else {
                false
            }
        }
        None => {
            map.insert(v, target);
            true
        }
    }
}

fn mark_field_written(mask: &mut Option<u16>, field: u32) {
    if let Some(bits) = mask {
        if field < 16 {
            *bits |= 1u16 << field;
        } else {
            *mask = None;
        }
    }
}

fn borrow_child_target(parent: ViewTarget, path: &[Proj], through_pointer: bool) -> ViewTarget {
    if let ViewTarget::Field(fi) = parent {
        return ViewTarget::Field(fi);
    }
    let rest = if through_pointer {
        path.get(1..).unwrap_or_default()
    } else {
        path
    };
    for proj in rest {
        if let Proj::Field { field, .. } = proj {
            return ViewTarget::Field(*field);
        }
    }
    ViewTarget::Whole
}

/// The verdict one op passes on one tracked value.
enum Verdict {
    /// A field read: nothing more to track.
    Fine,
    /// A write targeting either the whole aggregate (`None`) or one top-level field (`Some(fi)`).
    Wrote(Option<u32>),
    /// The op's result is the same aggregate (or sub-aggregate).
    Object(ViewTarget),
    /// The op's result is another pointer into the aggregate (or subfield).
    View(ViewTarget),
    /// The op's result is a scalar subfield view inside an enum (`&mut (*p).field`).
    SubView,
    /// The value is a direct call argument, at these positions.
    Forward(ItemId, Vec<usize>),
    Escape,
}

fn summarize_one(
    func: &Func,
    table: &TypeTable,
    index: &UseIndex,
    param: ValueId,
    kind: ParamKind,
) -> ParamUse {
    if kind == ParamKind::Slice {
        return summarize_slice(func, table, index, param);
    }
    let mut objects: BTreeMap<ValueId, ViewTarget> = BTreeMap::new();
    let mut views: BTreeMap<ValueId, ViewTarget> = BTreeMap::new();
    let mut sub_views: BTreeSet<ValueId> = BTreeSet::new();
    match kind {
        ParamKind::ByValue => {
            objects.insert(param, ViewTarget::Whole);
        }
        ParamKind::ByRef | ParamKind::ByRefScalar | ParamKind::ByRefEnum => {
            views.insert(param, ViewTarget::Whole);
        }
        ParamKind::Slice => unreachable!("handled above"),
    }
    let mut use_ = ParamUse::default();
    let mut written_mask: Option<u16> = Some(0);
    // The maps/sets only grow monotonically, so re-walking until none changes terminates.
    loop {
        let mut changed = false;
        let tracked: Vec<(ValueId, TrackedRole, ViewTarget)> = objects
            .iter()
            .map(|(v, t)| (*v, TrackedRole::Object, *t))
            .chain(views.iter().map(|(v, t)| (*v, TrackedRole::View, *t)))
            .chain(
                sub_views
                    .iter()
                    .map(|v| (*v, TrackedRole::SubView, ViewTarget::Whole)),
            )
            .collect();
        for (v, role, target) in tracked {
            if index.has_any_terminator_use(v) {
                use_.escapes = true;
            }
            for site in index.ops.get(&v).map(Vec::as_slice).unwrap_or_default() {
                let op = index.op(func, *site);
                match classify(op, v, role, target, kind, func, table) {
                    Verdict::Fine => {}
                    // A `Deref` of a view yields either the aggregate itself, which is another
                    // object to track, or one scalar field, which is a plain read.
                    Verdict::Object(child_target) => match op.result {
                        Some(result) => {
                            let aggregate = !matches!(op.kind, OpKind::Deref(_))
                                || table.needs_clone(func.values[result].ty);
                            if aggregate {
                                changed |= insert_target(&mut objects, result, child_target);
                            }
                        }
                        None => use_.escapes = true,
                    },
                    Verdict::View(child_target) => match op.result {
                        Some(result) => {
                            changed |= insert_target(&mut views, result, child_target);
                        }
                        None => use_.escapes = true,
                    },
                    Verdict::SubView => match op.result {
                        Some(result) => {
                            changed |= sub_views.insert(result);
                        }
                        None => use_.escapes = true,
                    },
                    Verdict::Wrote(field_opt) => {
                        use_.written = true;
                        use_.mutated = true;
                        match field_opt {
                            Some(field) => mark_field_written(&mut written_mask, field),
                            None => written_mask = None,
                        }
                    }
                    Verdict::Forward(item, positions) => {
                        use_.written = true;
                        if kind == ParamKind::ByValue && role == TrackedRole::View {
                            use_.mutated = true;
                        }
                        for position in positions {
                            use_.forwards.insert((item, position));
                            if kind == ParamKind::ByRef {
                                match target {
                                    ViewTarget::Whole => {
                                        use_.whole_forwards.insert((item, position));
                                    }
                                    ViewTarget::Field(fi) => {
                                        mark_field_written(&mut written_mask, fi);
                                    }
                                }
                            }
                        }
                    }
                    Verdict::Escape => use_.escapes = true,
                }
            }
        }
        if use_.escapes || !changed {
            break;
        }
    }
    if kind == ParamKind::ByRef {
        use_.written_fields = written_mask;
    }
    use_
}

fn merge_field_set(
    map: &mut BTreeMap<ValueId, BTreeSet<u32>>,
    key: ValueId,
    fields: &BTreeSet<u32>,
) -> bool {
    let entry = map.entry(key).or_default();
    let before = entry.len();
    entry.extend(fields.iter().copied());
    entry.len() > before
}

struct SliceTraceState {
    views: BTreeSet<ValueId>,
    slice_aggs: BTreeMap<ValueId, BTreeSet<u32>>,
    slice_agg_views: BTreeMap<ValueId, BTreeSet<u32>>,
    slice_field_views: BTreeSet<ValueId>,
    deferred_set_fields: Vec<(ValueId, u32)>,
    deferred_store_throughs: Vec<ValueId>,
}

fn step_slice_aggs(
    func: &Func,
    table: &TypeTable,
    index: &UseIndex,
    state: &mut SliceTraceState,
    use_: &mut ParamUse,
) -> bool {
    let mut changed = false;
    let cur_aggs: Vec<(ValueId, BTreeSet<u32>)> = state
        .slice_aggs
        .iter()
        .map(|(k, v)| (*k, v.clone()))
        .collect();
    for (agg, slice_fields) in cur_aggs {
        if index.term_escapes.contains(&agg) {
            use_.escapes = true;
        }
        if let Some(targets) = index.edge_targets.get(&agg) {
            let agg_ty = func.ty(agg);
            for &target_param in targets {
                if agg_ty.is_some() && func.ty(target_param) == agg_ty {
                    let was_present = state.slice_aggs.contains_key(&target_param);
                    let grew = merge_field_set(&mut state.slice_aggs, target_param, &slice_fields);
                    changed |= !was_present || grew;
                } else {
                    use_.escapes = true;
                }
            }
        }
        for site in index.ops.get(&agg).map(Vec::as_slice).unwrap_or_default() {
            let op = index.op(func, *site);
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) if *src == agg => {
                    if let Some(result) = op.result {
                        let was_present = state.slice_aggs.contains_key(&result);
                        let grew = merge_field_set(&mut state.slice_aggs, result, &slice_fields);
                        changed |= !was_present || grew;
                    } else {
                        use_.escapes = true;
                    }
                }
                OpKind::Field {
                    base,
                    variant: None,
                    field,
                } if *base == agg => {
                    if slice_fields.contains(field) {
                        match op.result {
                            Some(res)
                                if func.ty(res).is_some_and(|ty| is_slice_ptr_ty(table, ty)) =>
                            {
                                changed |= state.views.insert(res);
                            }
                            _ => use_.escapes = true,
                        }
                    }
                }
                OpKind::SetField {
                    base,
                    field,
                    v: rhs,
                    ..
                } if *base == agg && *rhs != agg => {
                    if state.views.contains(rhs) {
                        if let Some(fset) = state.slice_aggs.get_mut(&agg) {
                            changed |= fset.insert(*field);
                        }
                    }
                }
                OpKind::BorrowView {
                    root: Root::Value(root),
                    path,
                    ..
                } if *root == agg && view_path(path, false) => {
                    let Some(result) = op.result else {
                        use_.escapes = true;
                        continue;
                    };
                    if path.is_empty() {
                        let was_present = state.slice_agg_views.contains_key(&result);
                        let grew =
                            merge_field_set(&mut state.slice_agg_views, result, &slice_fields);
                        changed |= !was_present || grew;
                    } else if let Some(Proj::Field { field, .. }) = path.first() {
                        if slice_fields.contains(field) {
                            if path.len() == 1 {
                                changed |= state.slice_field_views.insert(result);
                            } else {
                                use_.escapes = true;
                            }
                        }
                    } else {
                        use_.escapes = true;
                    }
                }
                OpKind::Drop {
                    root: Root::Value(root),
                    path,
                    glue: DropGlue::None,
                } if *root == agg && path.is_empty() => {}
                _ => use_.escapes = true,
            }
        }
    }
    changed
}

fn step_slice_agg_views(
    func: &Func,
    table: &TypeTable,
    index: &UseIndex,
    state: &mut SliceTraceState,
    use_: &mut ParamUse,
) -> bool {
    let mut changed = false;
    let cur_agg_views: Vec<(ValueId, BTreeSet<u32>)> = state
        .slice_agg_views
        .iter()
        .map(|(k, v)| (*k, v.clone()))
        .collect();
    for (agg_v, slice_fields) in cur_agg_views {
        if index.has_any_terminator_use(agg_v) {
            use_.escapes = true;
        }
        for site in index.ops.get(&agg_v).map(Vec::as_slice).unwrap_or_default() {
            let op = index.op(func, *site);
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) if *src == agg_v => {
                    if let Some(result) = op.result {
                        let was_present = state.slice_agg_views.contains_key(&result);
                        let grew =
                            merge_field_set(&mut state.slice_agg_views, result, &slice_fields);
                        changed |= !was_present || grew;
                    } else {
                        use_.escapes = true;
                    }
                }
                OpKind::Deref(ptr) if *ptr == agg_v => {
                    if let Some(result) = op.result {
                        let was_present = state.slice_aggs.contains_key(&result);
                        let grew = merge_field_set(&mut state.slice_aggs, result, &slice_fields);
                        changed |= !was_present || grew;
                    } else {
                        use_.escapes = true;
                    }
                }
                OpKind::StoreThrough { ptr, v: rhs } if *ptr == agg_v && *rhs != agg_v => {}
                OpKind::BorrowView {
                    root: Root::Value(root),
                    path,
                    ..
                } if *root == agg_v && view_path(path, true) => {
                    let Some(result) = op.result else {
                        use_.escapes = true;
                        continue;
                    };
                    let rest = &path[1..];
                    if rest.is_empty() {
                        let was_present = state.slice_agg_views.contains_key(&result);
                        let grew =
                            merge_field_set(&mut state.slice_agg_views, result, &slice_fields);
                        changed |= !was_present || grew;
                    } else if let Some(Proj::Field { field, .. }) = rest.first() {
                        if slice_fields.contains(field) {
                            if rest.len() == 1 {
                                changed |= state.slice_field_views.insert(result);
                            } else {
                                use_.escapes = true;
                            }
                        }
                    } else {
                        use_.escapes = true;
                    }
                }
                OpKind::Drop {
                    root: Root::Value(root),
                    path,
                    glue: DropGlue::None,
                } if *root == agg_v && path.is_empty() => {}
                _ => use_.escapes = true,
            }
        }
    }

    let cur_field_views: Vec<ValueId> = state.slice_field_views.iter().copied().collect();
    for fv in cur_field_views {
        if index.has_any_terminator_use(fv) {
            use_.escapes = true;
        }
        for site in index.ops.get(&fv).map(Vec::as_slice).unwrap_or_default() {
            let op = index.op(func, *site);
            match &op.kind {
                OpKind::Copy(src) | OpKind::Move(src) if *src == fv => match op.result {
                    Some(result) => changed |= state.slice_field_views.insert(result),
                    None => use_.escapes = true,
                },
                OpKind::BorrowView {
                    root: Root::Value(root),
                    path,
                    ..
                } if *root == fv && path.as_slice() == [Proj::Deref] => match op.result {
                    Some(result) => changed |= state.slice_field_views.insert(result),
                    None => use_.escapes = true,
                },
                OpKind::Deref(ptr) if *ptr == fv => match op.result {
                    Some(res) if func.ty(res).is_some_and(|ty| is_slice_ptr_ty(table, ty)) => {
                        changed |= state.views.insert(res);
                    }
                    _ => use_.escapes = true,
                },
                OpKind::StoreThrough { ptr, v: rhs } if *ptr == fv && *rhs != fv => {}
                OpKind::Drop {
                    root: Root::Value(root),
                    path,
                    glue: DropGlue::None,
                } if *root == fv && path.is_empty() => {}
                _ => use_.escapes = true,
            }
        }
    }
    changed
}

fn summarize_slice(func: &Func, table: &TypeTable, index: &UseIndex, param: ValueId) -> ParamUse {
    let mut state = SliceTraceState {
        views: BTreeSet::from([param]),
        slice_aggs: BTreeMap::new(),
        slice_agg_views: BTreeMap::new(),
        slice_field_views: BTreeSet::new(),
        deferred_set_fields: Vec::new(),
        deferred_store_throughs: Vec::new(),
    };
    let mut use_ = ParamUse::default();

    loop {
        let mut changed = false;

        let cur_views: Vec<ValueId> = state.views.iter().copied().collect();
        for v in cur_views {
            if index.term_escapes.contains(&v) {
                use_.escapes = true;
            }
            if let Some(targets) = index.edge_targets.get(&v) {
                for &target_param in targets {
                    if func
                        .ty(target_param)
                        .is_some_and(|ty| is_slice_ptr_ty(table, ty))
                    {
                        changed |= state.views.insert(target_param);
                    } else {
                        use_.escapes = true;
                    }
                }
            }
            for site in index.ops.get(&v).map(Vec::as_slice).unwrap_or_default() {
                let op = index.op(func, *site);
                match &op.kind {
                    OpKind::Copy(source) | OpKind::Move(source) if *source == v => {
                        match op.result {
                            Some(result) => changed |= state.views.insert(result),
                            None => use_.escapes = true,
                        }
                    }
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v: source,
                        ..
                    } if *source == v => {}
                    OpKind::BorrowView {
                        root: Root::Value(root),
                        path,
                        ..
                    }
                    | OpKind::RawView {
                        root: Root::Value(root),
                        path,
                        ..
                    } if *root == v && slice_path(path) => {
                        if path.len() == 1
                            || path
                                .iter()
                                .any(|proj| matches!(proj, Proj::Subslice { .. }))
                        {
                            match op.result {
                                Some(result) => changed |= state.views.insert(result),
                                None => use_.escapes = true,
                            }
                        }
                    }
                    OpKind::SliceView { ptr, .. } if *ptr == v => match op.result {
                        Some(result) => changed |= state.views.insert(result),
                        None => use_.escapes = true,
                    },
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr | CastKind::PointerCoercion | CastKind::Subtype,
                        v: source,
                        to,
                        ..
                    } if *source == v => {
                        if is_slice_ptr_ty(table, *to) {
                            match op.result {
                                Some(result) => changed |= state.views.insert(result),
                                None => use_.escapes = true,
                            }
                        } else if !is_sized_ptr_ty(table, *to) {
                            use_.escapes = true;
                        }
                    }
                    OpKind::Drop {
                        root: Root::Value(root),
                        path,
                        glue: DropGlue::None,
                    } if *root == v && path.is_empty() => {}
                    OpKind::Aggregate {
                        ty,
                        variant: 0,
                        active_field: None,
                        fields,
                    } if fields.contains(&v) && candidates::shape(table, *ty, 0).is_some() => {
                        if let Some(agg) = op.result {
                            let fset: BTreeSet<u32> = fields
                                .iter()
                                .enumerate()
                                .filter(|(_, f)| **f == v)
                                .map(|(i, _)| i as u32)
                                .collect();
                            let was_present = state.slice_aggs.contains_key(&agg);
                            let grew = merge_field_set(&mut state.slice_aggs, agg, &fset);
                            changed |= !was_present || grew;
                        } else {
                            use_.escapes = true;
                        }
                    }
                    OpKind::SetField {
                        base,
                        field,
                        v: rhs,
                        ..
                    } if *rhs == v => {
                        if let Some(fset) = state.slice_aggs.get_mut(base) {
                            changed |= fset.insert(*field);
                        } else {
                            state.deferred_set_fields.push((*base, *field));
                        }
                    }
                    OpKind::StoreThrough { ptr, v: rhs } if *rhs == v => {
                        if !state.slice_field_views.contains(ptr) {
                            state.deferred_store_throughs.push(*ptr);
                        }
                    }
                    OpKind::Call {
                        callee: Callee::Direct { item, .. },
                        args,
                        host: None,
                        ..
                    } => {
                        let positions: Vec<usize> = args
                            .iter()
                            .enumerate()
                            .filter(|(_, arg)| **arg == v)
                            .map(|(position, _)| position)
                            .collect();
                        if positions.is_empty() {
                            use_.escapes = true;
                        } else {
                            use_.written = true;
                            use_.forwards
                                .extend(positions.into_iter().map(|position| (*item, position)));
                        }
                    }
                    _ => use_.escapes = true,
                }
            }
        }

        changed |= step_slice_aggs(func, table, index, &mut state, &mut use_);
        changed |= step_slice_agg_views(func, table, index, &mut state, &mut use_);

        if use_.escapes || !changed {
            break;
        }
    }
    if !use_.escapes {
        for (base, field) in state.deferred_set_fields {
            if !state
                .slice_aggs
                .get(&base)
                .is_some_and(|fset| fset.contains(&field))
            {
                use_.escapes = true;
                break;
            }
        }
    }
    if !use_.escapes {
        for ptr in state.deferred_store_throughs {
            if !state.slice_field_views.contains(&ptr) {
                use_.escapes = true;
                break;
            }
        }
    }
    use_
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum TrackedRole {
    Object,
    View,
    SubView,
}

/// What `op` does with `v`, which is an aggregate, a pointer into one, or a subfield view.
///
/// Every arm is a use this module can prove reads or writes a field. The wildcard is an escape,
/// deliberately: a rule that is not written down here is not one the plan may rely on.
fn classify(
    op: &Op,
    v: ValueId,
    role: TrackedRole,
    target: ViewTarget,
    kind: ParamKind,
    func: &Func,
    table: &TypeTable,
) -> Verdict {
    // The positions that let the aggregate itself out, whatever else the op does with it.
    let escaping = match &op.kind {
        OpKind::SetField { v: stored, .. } => *stored == v,
        OpKind::StoreThrough { v: stored, .. } => *stored == v,
        OpKind::Aggregate { fields, .. } => fields.contains(&v),
        _ => false,
    };
    if escaping {
        return Verdict::Escape;
    }
    if role == TrackedRole::SubView {
        return match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) if *src == v => Verdict::SubView,
            OpKind::Deref(ptr) if *ptr == v => match op.result.and_then(|r| func.ty(r)) {
                Some(ty) if !table.needs_clone(ty) => Verdict::Fine,
                _ => Verdict::Escape,
            },
            OpKind::StoreThrough { ptr, .. } if *ptr == v => Verdict::Wrote(None),
            _ => Verdict::Escape,
        };
    }
    let is_view = role == TrackedRole::View;
    if kind == ParamKind::ByRefScalar {
        return match &op.kind {
            OpKind::Copy(src) | OpKind::Move(src) if *src == v => Verdict::View(target),
            OpKind::Deref(ptr) if *ptr == v => Verdict::Fine,
            OpKind::StoreThrough { ptr, .. } if *ptr == v => Verdict::Wrote(None),
            OpKind::BorrowView {
                root: Root::Value(root),
                path,
                ..
            } if *root == v && path.as_slice() == [Proj::Deref] => Verdict::View(target),
            OpKind::Call {
                callee: Callee::Direct { item, .. },
                args,
                host: None,
                ..
            } => {
                let positions: Vec<usize> = args
                    .iter()
                    .enumerate()
                    .filter(|(_, arg)| **arg == v)
                    .map(|(position, _)| position)
                    .collect();
                match positions.is_empty() {
                    false => Verdict::Forward(*item, positions),
                    true => Verdict::Escape,
                }
            }
            _ => Verdict::Escape,
        };
    }
    if kind == ParamKind::ByRefEnum {
        return match &op.kind {
            OpKind::Copy(_) | OpKind::Move(_) => match is_view {
                true => Verdict::View(target),
                false => Verdict::Object(target),
            },
            OpKind::Discriminant(base) if !is_view && *base == v => Verdict::Fine,
            OpKind::Field { base, .. } if !is_view && *base == v => Verdict::Fine,
            OpKind::SetField { base, .. } | OpKind::SetDiscriminant { base, .. }
                if !is_view && *base == v =>
            {
                Verdict::Wrote(None)
            }
            OpKind::Deref(ptr) if is_view && *ptr == v => Verdict::Object(target),
            OpKind::StoreThrough { ptr, .. } if is_view && *ptr == v => Verdict::Wrote(None),
            OpKind::BorrowView {
                root: Root::Value(root),
                path,
                ..
            } if is_view && *root == v => {
                if path.as_slice() == [Proj::Deref] {
                    Verdict::View(target)
                } else if enum_subfield_path(path) {
                    Verdict::SubView
                } else {
                    Verdict::Escape
                }
            }
            OpKind::Call {
                callee: Callee::Direct { item, .. },
                args,
                host: None,
                ..
            } if is_view => {
                let positions: Vec<usize> = args
                    .iter()
                    .enumerate()
                    .filter(|(_, arg)| **arg == v)
                    .map(|(position, _)| position)
                    .collect();
                match positions.is_empty() {
                    false => Verdict::Forward(*item, positions),
                    true => Verdict::Escape,
                }
            }
            _ => Verdict::Escape,
        };
    }
    match &op.kind {
        OpKind::Copy(_) | OpKind::Move(_) => match is_view {
            true => Verdict::View(target),
            false => Verdict::Object(target),
        },
        OpKind::Field { base, .. } if !is_view && *base == v => Verdict::Fine,
        OpKind::SetField { base, field, .. } if !is_view && *base == v => match target {
            ViewTarget::Whole => Verdict::Wrote(Some(*field)),
            ViewTarget::Field(fi) => Verdict::Wrote(Some(fi)),
        },
        OpKind::SetDiscriminant { base, .. } if !is_view && *base == v => match target {
            ViewTarget::Whole => Verdict::Wrote(None),
            ViewTarget::Field(fi) => Verdict::Wrote(Some(fi)),
        },
        OpKind::Discriminant(base) if !is_view && *base == v => Verdict::Fine,
        OpKind::Deref(ptr) if is_view && *ptr == v => Verdict::Object(target),
        OpKind::StoreThrough { ptr, .. } if is_view && *ptr == v => match target {
            ViewTarget::Whole => Verdict::Wrote(None),
            ViewTarget::Field(fi) => Verdict::Wrote(Some(fi)),
        },
        // `lower/ssa.rs` writes `(*self).field = x` as a mutable view of the parameter and a
        // store through it. Its path starts with the `Deref` when the root is a pointer.
        OpKind::BorrowView {
            root: Root::Value(root),
            path,
            ..
        } if *root == v && view_path(path, is_view) => {
            Verdict::View(borrow_child_target(target, path, is_view))
        }
        OpKind::Call {
            callee: Callee::Direct { item, .. },
            args,
            host: None,
            ..
        } => {
            let positions: Vec<usize> = args
                .iter()
                .enumerate()
                .filter(|(_, arg)| **arg == v)
                .map(|(position, _)| position)
                .collect();
            match positions.is_empty() {
                false => Verdict::Forward(*item, positions),
                // The value is the callee operand rather than an argument.
                true => Verdict::Escape,
            }
        }
        _ => Verdict::Escape,
    }
}

/// Whether `ty` is a slice reference or raw slice pointer (`&[T]`, `&mut [T]`, `*const [T]`,
/// `*mut [T]`).
pub(crate) fn is_slice_ptr_ty(table: &TypeTable, ty: crate::jir::semantic::TypeId) -> bool {
    let Some(pointee) = (match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            Some(*pointee)
        }
        _ => None,
    }) else {
        return false;
    };
    matches!(
        table.get(table.peeled(pointee)).map(|d| &d.kind),
        Some(TypeKind::Slice(_))
    )
}

/// Whether `ty` is a reference or raw pointer to a sized pointee (e.g. `*const T`, `*mut u8`).
pub(crate) fn is_sized_ptr_ty(table: &TypeTable, ty: crate::jir::semantic::TypeId) -> bool {
    let Some(pointee) = (match table.get(table.peeled(ty)).map(|d| &d.kind) {
        Some(TypeKind::Reference { pointee, .. } | TypeKind::RawPointer { pointee, .. }) => {
            Some(*pointee)
        }
        _ => None,
    }) else {
        return false;
    };
    table
        .get(table.peeled(pointee))
        .is_some_and(|d| d.layout.sized)
}

/// A place walk that consumes a slice through its data, never its materialized fat-pointer
/// identity. Rust begins these paths with `Deref`; the remainder stays within an element or a
/// subslice.
pub(crate) fn slice_path(path: &[Proj]) -> bool {
    matches!(path.first(), Some(Proj::Deref))
        && path[1..].iter().all(|proj| {
            matches!(
                proj,
                Proj::Index(_)
                    | Proj::ConstantIndex { .. }
                    | Proj::Subslice { .. }
                    | Proj::Field { .. }
                    | Proj::Downcast { .. }
            )
        })
}

/// Whether a place path through a `&mut Enum` stays within a scalar field projection behind `Deref`.
fn enum_subfield_path(path: &[Proj]) -> bool {
    matches!(path.first(), Some(Proj::Deref))
        && path.len() >= 2
        && path[1..]
            .iter()
            .all(|proj| matches!(proj, Proj::Field { .. } | Proj::Downcast { .. }))
        && path[1..]
            .iter()
            .any(|proj| matches!(proj, Proj::Field { .. }))
}

/// Whether a place path stays inside the aggregate: fields and downcasts, after the one `Deref`
/// that a pointer root starts with. An `Index` operand is a runtime value, so an indexed path is
/// not a field access this module can name.
fn view_path(path: &[Proj], through_pointer: bool) -> bool {
    let rest = match (through_pointer, path.first()) {
        (true, Some(Proj::Deref)) => &path[1..],
        (true, _) => return false,
        (false, _) => path,
    };
    rest.iter()
        .all(|proj| matches!(proj, Proj::Field { .. } | Proj::Downcast { .. }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jir::interns::StrId;
    use crate::jir::origin::{CallerLocation, OriginId};
    use crate::jir::repr::{FuncBuilder, RTerm};
    use crate::jir::semantic::{AbiSignature, CastKind, DefinitionId, Signature, TypeId};
    use crate::jir::types::{
        EnumRepr, FieldDescriptor, FieldKey, JsFacts, LayoutFacts, NominalForm, TypeDescriptor,
        TypeKind, TypeMeta, VariantDescriptor,
    };

    const O: OriginId = OriginId(0);
    const I32: TypeId = TypeId(1);
    const REF_I32: TypeId = TypeId(2);
    const PTR_I32: TypeId = TypeId(3);
    const ENUM: TypeId = TypeId(4);
    const REF_ENUM: TypeId = TypeId(5);
    const UNIT: TypeId = TypeId(6);

    fn item(n: u64) -> ItemId {
        ItemId {
            definition: DefinitionId {
                crate_id: 0,
                local_hash: n,
            },
            instantiation: u128::from(n),
        }
    }

    fn sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
        Signature {
            arguments,
            result,
            abi: AbiSignature::default(),
        }
    }

    fn desc(
        id: TypeId,
        kind: TypeKind,
        indirect: bool,
        enum_repr: Option<EnumRepr>,
    ) -> TypeDescriptor {
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts {
                sized: true,
                zst: id == UNIT,
                size: Some(if id == UNIT { 0 } else { 4 }),
                ..LayoutFacts::default()
            },
            meta: TypeMeta::default(),
            js: JsFacts {
                int: None,
                is_indirect: indirect,
                needs_clone: indirect,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                unsized_tail: None,
                enum_repr,
                is_primitive_enum: false,
                pointer_form: None,
                byte_element: false,
                fields: Vec::new(),
            },
        }
    }

    fn table() -> TypeTable {
        let mut t = TypeTable::new();
        t.insert(desc(
            I32,
            TypeKind::Integer {
                signed: true,
                bits: 32,
            },
            false,
            None,
        ));
        t.insert(desc(
            REF_I32,
            TypeKind::Reference {
                pointee: I32,
                mutable: true,
            },
            false,
            None,
        ));
        t.insert(desc(
            PTR_I32,
            TypeKind::RawPointer {
                pointee: I32,
                mutable: false,
            },
            false,
            None,
        ));
        t.insert(desc(UNIT, TypeKind::Tuple(Vec::new()), false, None));
        t.insert(desc(
            ENUM,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 10,
                },
                args: Vec::new(),
                form: NominalForm::Enum,
                variants: vec![
                    VariantDescriptor {
                        name: StrId(0),
                        fields: Vec::new(),
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: StrId(0),
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: I32,
                            offset: 0,
                        }],
                        logical_discr: 1,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ],
                niche: None,
            },
            true,
            Some(EnumRepr::Tag { fieldless: false }),
        ));
        t.insert(desc(
            REF_ENUM,
            TypeKind::Reference {
                pointee: ENUM,
                mutable: true,
            },
            false,
            None,
        ));
        t
    }

    #[test]
    fn by_ref_scalar_allows_deref_store_reborrow_and_rejects_raw_cast() {
        let t = table();
        let mut b = FuncBuilder::new(item(1), sig(vec![REF_I32], UNIT));
        let p = b.param(REF_I32, O);
        let reborrow = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(p),
                path: vec![Proj::Deref],
                mutable: true,
            },
            REF_I32,
            O,
        );
        let v = b.op(FuncBuilder::ENTRY, OpKind::Deref(reborrow), I32, O);
        b.effect(FuncBuilder::ENTRY, OpKind::StoreThrough { ptr: p, v }, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let summary = summarize(&b.finish(), &t, &[Some(ParamKind::ByRefScalar)]);
        assert!(!summary[0].escapes);
        assert!(summary[0].written);
        assert!(summary[0].mutated);

        let mut escaping = FuncBuilder::new(item(2), sig(vec![REF_I32], UNIT));
        let p2 = escaping.param(REF_I32, O);
        let _cast = escaping.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p2,
                from: REF_I32,
                to: PTR_I32,
            },
            PTR_I32,
            O,
        );
        escaping.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let summary2 = summarize(&escaping.finish(), &t, &[Some(ParamKind::ByRefScalar)]);
        assert!(summary2[0].escapes);
    }

    #[test]
    fn by_ref_enum_allows_deref_discr_store_and_rejects_escaping_subfield() {
        let t = table();
        let mut b = FuncBuilder::new(item(3), sig(vec![REF_ENUM], UNIT));
        let p = b.param(REF_ENUM, O);
        let cur = b.op(FuncBuilder::ENTRY, OpKind::Deref(p), ENUM, O);
        let _d = b.op(FuncBuilder::ENTRY, OpKind::Discriminant(cur), I32, O);
        let f = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: cur,
                variant: Some(1),
                field: 0,
            },
            I32,
            O,
        );
        let agg = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: ENUM,
                variant: 1,
                active_field: None,
                fields: vec![f],
            },
            ENUM,
            O,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough { ptr: p, v: agg },
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let summary = summarize(&b.finish(), &t, &[Some(ParamKind::ByRefEnum)]);
        assert!(!summary[0].escapes);
        assert!(summary[0].written);

        // Passing a subfield borrow `&mut (*p).field` to another call must escape!
        let mut escaping = FuncBuilder::new(item(4), sig(vec![REF_ENUM], UNIT));
        let p2 = escaping.param(REF_ENUM, O);
        let sub = escaping.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(p2),
                path: vec![
                    Proj::Deref,
                    Proj::Downcast { variant: 1 },
                    Proj::Field { field: 0, ty: I32 },
                ],
                mutable: true,
            },
            REF_I32,
            O,
        );
        escaping.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: crate::jir::semantic::Callee::Direct {
                    item: item(9),
                    link_name: StrId(0),
                },
                function: None,
                args: vec![sub],
                track_caller: CallerLocation::None,
                semantic: crate::jir::semantic::CallSemantic::Ordinary,
                host: None,
            },
            O,
        );
        escaping.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let summary2 = summarize(&escaping.finish(), &t, &[Some(ParamKind::ByRefEnum)]);
        assert!(summary2[0].escapes);
    }
}
