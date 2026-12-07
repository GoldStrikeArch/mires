//! SSA construction: a JIR-S body becomes a JIR-R [`Func`].
//!
//! The algorithm is Braun et al.'s on-the-fly construction ("Simple and Efficient Construction of
//! Static Single Assignment Form", CC 2013) over the reachable blocks of the body: every MIR
//! local that stays a value has a current definition per block, a read that finds none in the
//! current block asks the predecessors, a block with several predecessors gets a block parameter
//! (JIR-R's phi), and a parameter whose operands all agree is removed again. Blocks are filled in
//! reverse postorder and sealed once every predecessor is filled, so a loop header keeps an
//! incomplete parameter until its back edge arrives.
//!
//! # Which locals are cells
//!
//! A local is a [`CellDef`] rather than a run of SSA values when it is:
//!
//! * **address-taken and direct** — a reference, raw pointer, or drop with glue is taken of the
//!   local itself (v1 `uses.rs` `bare_borrowed`: no projection, or only downcasts, opaque casts,
//!   and fields of transparent wrappers) and the type is not indirect. Such a cell is `boxed`
//!   (`[v]` in the baseline), the one place a `{ buf, off }` slot can point at. A borrow an
//!   argument on its way to a `view-abi` marker takes is discounted, as v1 does (`consumed`).
//! * **written through projections and never assigned whole** — the storage has to exist before the
//!   first field write, and a cell's does.
//! * **read where no definition reaches** — a drop guarded by a drop flag reads a local that one
//!   path never initialized; JIR-R has no undefined value to pass along that edge, and a cell is
//!   exactly storage that may be uninitialized. Found in the first pass and demoted for a second.
//!
//! Everything else is SSA values: aggregates included, written through projections with
//! `SetField`/`StoreThrough` on the reaching value's storage (JIR-R's value semantics say that is
//! the storage the borrow checker proved unique).
//!
//! # Moves
//!
//! A MIR `move` of a bare local whose type has an object identity (`needs_clone`) becomes a
//! `Move` op, so the verifier's use-after-move check has teeth; a local a `Drop` terminator names
//! is exempt, because a drop guarded by a drop flag legitimately follows a move on another path.
//! Should the verifier still reject a move, the function is rebuilt without any.
//!
//! # What declines
//!
//! Every shape this pass cannot express is a [`Decline::Lower`] naming the class: an
//! `async_drop` edge, a `dyn` pointer built from parts, a `copy_nonoverlapping` statement whose
//! name the interns lack, a `SetDiscriminant` of a non-enum, a spread argument that is not a
//! tuple, a JIR-R function the verifier rejects for anything but a move. Two shapes are carried
//! with a stand-in rather than declined, since the lowering never reads the type in question: a
//! `#[track_caller]` body whose `Location` type the table does not describe (the `$loc`
//! parameter takes the signature's result type) and a synthetic view of a pointer-typed place
//! with no reference type in the table (`plan.rs`, "Synthetic views").

use std::collections::{BTreeMap, BTreeSet};

use rcgjs_object::index_vec::{Idx, IndexVec};

use crate::jir::decline::{Decline, LowerDecline, OpClass};
use crate::jir::interns::{Interns, StrId};
use crate::jir::origin::{CallerLocation, OriginId, OriginTable};
use crate::jir::repr::{
    BlockTarget, CellId, Func, FuncBuilder, InvokeOp, OpKind, PreAbi, Proj, RAssertMessage,
    RBlockId, RCallee, RTerm, Root, SwitchCase, ThrowingOpKind, ValueId, VerifiedFunc,
};
use crate::jir::semantic::{
    AggregateKind, AssertMessage, BlockId, BlockTable, Body, BorrowKind, Call, Callee, CastKind,
    ConstTree, Constant, FnBody, LocalId, LocalRole, LocalTable, Operand, OperandKind, Place,
    Projection, Rvalue, StatementKind, TerminateReason, Terminator, TypeId, Unwind,
};
use crate::jir::types::{AdtKind, EnumRepr, IntWidth, TypeKind, TypeTable};
use crate::jir::VerifyErrorKind;

use super::plan::{placeholder_view_ok, NO_ORIGIN};

/// Builds the JIR-R function of `body`.
///
/// `origins` is the body's origin table when the object carried one; without it every op and
/// value carries [`NO_ORIGIN`]. The result passes `Func::verify` or this returns a decline.
#[cfg(test)]
pub fn build(
    body: &Body,
    origins: Option<&OriginTable>,
    table: &TypeTable,
    interns: &Interns,
) -> Result<VerifiedFunc<PreAbi>, Decline> {
    build_with(body, origins, table, interns, false)
}

/// [`build`], with the choice v1's per-item optimizer made: `fold_runtime_checks` takes the
/// decided edge of a `SwitchInt` on a `RuntimeCheck` constant (`ub_checks`) and leaves the other
/// arm — the `precondition_check` call — unreachable, exactly as v1's `ast-dce` folded
/// `if (false)` before an item's references were taken. Pass `opts.applies(OptimizerPass::AstDce)`
/// so the lane's references agree with the baseline's item for item; folding when the baseline
/// did not (or the reverse) makes the two lanes reach different items.
pub fn build_with(
    body: &Body,
    origins: Option<&OriginTable>,
    table: &TypeTable,
    interns: &Interns,
    fold_runtime_checks: bool,
) -> Result<VerifiedFunc<PreAbi>, Decline> {
    let Some(fn_body) = body.as_fn() else {
        // Named by what the body IS, so a report groups the two non-function kinds apart: they
        // have their own lowerings (`js::function::lower_static`, `lower_vtable`) and reaching
        // here at all means the caller dispatched wrongly.
        let op = match body {
            Body::Static(_) => OpClass::Static,
            Body::Vtable(_) => OpClass::Vtable,
            Body::Function(_) => OpClass::Other,
        };
        return Err(decline(
            op,
            format!("{} bodies are not functions", body.kind_str()),
        ));
    };
    if fn_body.blocks.is_empty() {
        return Err(decline(OpClass::Region, "function body has no blocks"));
    }
    let mut analysis = Analysis::of(body, fn_body, table, interns);
    let mut cells: BTreeSet<LocalId> = analysis.cells.clone();
    let mut moves = true;
    // Demotion rounds: the first pass finds any local read where no definition reaches or any
    // direct-typed local whose synthetic view requires a boxed cell; a verifier `UseAfterMove`
    // demotes only the offending local(s) to cells while keeping move checking enabled for the
    // rest of the function, falling back to `moves = false` only if demotion fails to converge.
    for _ in 0..8 {
        let mut builder = Builder::new(
            fn_body,
            origins,
            table,
            interns,
            &analysis,
            &cells,
            BuildFlags {
                moves,
                fold_runtime_checks,
            },
        );
        builder.run()?;
        if !builder.undefined.is_empty() {
            cells.extend(builder.undefined.iter().copied());
            continue;
        }
        let (mut func, local_of_value) = builder.finish()?;
        let unboxed_value_locals = ensure_addressable_cells(&mut func, table, &local_of_value);
        if !unboxed_value_locals.is_empty() {
            for local in unboxed_value_locals {
                cells.insert(local);
                analysis.boxed.insert(local);
            }
            continue;
        }
        match func.try_into_verified_with_interns::<PreAbi>(interns) {
            Ok(verified) => return Ok(verified),
            Err(boxed) if moves && boxed.1.kind == VerifyErrorKind::UseAfterMove => {
                let (func, _) = *boxed;
                let offending = find_use_after_move_locals(&func, &local_of_value);
                let mut demoted_any = false;
                for local in offending {
                    if cells.insert(local) {
                        demoted_any = true;
                    }
                }
                if !demoted_any {
                    moves = false;
                }
                continue;
            }
            Err(boxed) => {
                let (_, err) = *boxed;
                return Err(decline(
                    OpClass::Region,
                    format!("JIR-R does not verify: {err}"),
                ));
            }
        }
    }
    Err(decline(
        OpClass::Region,
        "SSA construction did not converge in eight passes",
    ))
}

/// Identifies MIR locals whose SSA values trigger `UseAfterMove` in `func`, so only those
/// offending locals are demoted to addressable cells while keeping move checking enabled for
/// the rest of the function.
fn find_use_after_move_locals(
    func: &Func,
    local_of_value: &BTreeMap<ValueId, LocalId>,
) -> BTreeSet<LocalId> {
    let n_blocks = func.blocks.len();
    let n_vals = func.values.len();
    if n_blocks == 0 || n_vals == 0 {
        return BTreeSet::new();
    }
    let cfg = crate::opt::cfg::Cfg::of(func);
    let words = n_vals.div_ceil(64);
    let mut moved_in: Vec<Vec<u64>> = vec![vec![0u64; words]; n_blocks];
    let mut moved = vec![0u64; words];
    let set_bit = |bits: &mut [u64], v: ValueId| {
        let i = v.0 as usize;
        if i < n_vals {
            bits[i / 64] |= 1u64 << (i % 64);
        }
    };
    let clear_bit = |bits: &mut [u64], v: ValueId| {
        let i = v.0 as usize;
        if i < n_vals {
            bits[i / 64] &= !(1u64 << (i % 64));
        }
    };
    let has_bit = |bits: &[u64], v: ValueId| -> bool {
        let i = v.0 as usize;
        i < n_vals && (bits[i / 64] & (1u64 << (i % 64))) != 0
    };

    loop {
        let mut changed = false;
        for &bid in &cfg.doms.rpo {
            let bi = bid.0 as usize;
            let block = &func.blocks[bid];
            moved.copy_from_slice(&moved_in[bi]);
            for &param in &block.params {
                clear_bit(&mut moved, param);
            }
            for op in block.all_ops() {
                if let Some(def) = op.result {
                    clear_bit(&mut moved, def);
                }
                if let Some(v) = op.kind.moved() {
                    set_bit(&mut moved, v);
                }
            }
            for &succ in &cfg.doms.succs[bid] {
                let dst = &mut moved_in[succ.0 as usize];
                for (d, &s) in dst.iter_mut().zip(&moved) {
                    let next = *d | s;
                    if next != *d {
                        *d = next;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut bad_values: BTreeSet<ValueId> = BTreeSet::new();
    for &bid in &cfg.doms.rpo {
        let bi = bid.0 as usize;
        let block = &func.blocks[bid];
        moved.copy_from_slice(&moved_in[bi]);
        for &param in &block.params {
            clear_bit(&mut moved, param);
        }
        for op in block.all_ops() {
            op.kind.for_each_use(|v| {
                if has_bit(&moved, v) {
                    bad_values.insert(v);
                }
            });
            if let Some(def) = op.result {
                clear_bit(&mut moved, def);
            }
            if let Some(v) = op.kind.moved() {
                set_bit(&mut moved, v);
            }
        }
        block.term.for_each_use(|v| {
            if has_bit(&moved, v) {
                bad_values.insert(v);
            }
        });
    }

    let def_use = crate::opt::cfg::DefUse::of(func);
    let mut locals = BTreeSet::new();
    for v in bad_values {
        let mut cur = v;
        for _ in 0..8 {
            if let Some(&local) = local_of_value.get(&cur) {
                locals.insert(local);
                break;
            }
            match def_use.def_kind(func, cur) {
                Some(OpKind::Copy(src) | OpKind::Move(src)) => cur = *src,
                _ => break,
            }
        }
    }
    locals
}

/// Enforces the addressable-place invariant on `func`: any `BorrowView`, `RawView`, or non-empty
/// `Drop` whose projection path stays on the root (only `Downcast` and transparent `Field` steps)
/// and names a direct (non-indirect) place requires that root to live in a boxed cell.
///
/// - When the root is already a `Root::Cell(cell)`, promotes `cell.boxed = true` in place.
/// - When the root is a `Root::Value(v)` belonging to a MIR local, returns that `LocalId` so
///   [`build_with`] demotes it to a boxed cell in the next round.
fn ensure_addressable_cells(
    func: &mut Func,
    table: &TypeTable,
    local_of_value: &BTreeMap<ValueId, LocalId>,
) -> BTreeSet<LocalId> {
    let mut needs_boxing: BTreeSet<CellId> = BTreeSet::new();
    let mut demote_locals: BTreeSet<LocalId> = BTreeSet::new();

    let stays_direct_root = |start_ty: TypeId, path: &[Proj]| -> bool {
        let mut ty = start_ty;
        let mut variant: Option<u32> = None;
        for proj in path {
            match proj {
                Proj::Downcast { variant: v } => variant = Some(*v),
                Proj::Field { field, ty: fty } => {
                    let transparent = table
                        .field(ty, variant, *field)
                        .is_some_and(|f| f.key == crate::jir::types::FieldKey::Transparent);
                    if !transparent {
                        return false;
                    }
                    ty = *fty;
                    variant = None;
                }
                _ => return false,
            }
        }
        !table.is_indirect(ty)
    };

    for block in &func.blocks {
        for op in block.all_ops() {
            let (root, path) = match &op.kind {
                OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                    (root, path.as_slice())
                }
                OpKind::Drop {
                    root, path, glue, ..
                } if !matches!(glue, crate::jir::semantic::DropGlue::None) => {
                    (root, path.as_slice())
                }
                _ => continue,
            };
            match root {
                Root::Cell(cell) => {
                    if let Some(def) = func.cells.get(*cell) {
                        if !def.boxed && stays_direct_root(def.ty, path) {
                            needs_boxing.insert(*cell);
                        }
                    }
                }
                Root::Value(v) => {
                    if let Some(ty) = func.ty(*v) {
                        if stays_direct_root(ty, path) {
                            if let Some(&local) = local_of_value.get(v) {
                                demote_locals.insert(local);
                            }
                        }
                    }
                }
            }
        }
    }

    for cell in needs_boxing {
        if let Some(def) = func.cells.get_mut(cell) {
            def.boxed = true;
        }
    }
    demote_locals
}

fn decline(op: OpClass, detail: impl Into<String>) -> Decline {
    Decline::Lower(LowerDecline::Other {
        op,
        detail: detail.into(),
    })
}

// -------------------------------------------------------------------------------------------
// The pre-pass: what the body does with each local
// -------------------------------------------------------------------------------------------

/// What one local is used for (v1 `uses.rs` `LocalUse`, over JIR-S).
#[derive(Clone, Copy, Default, Debug)]
struct LocalUse {
    /// Assignments to the bare local, and calls whose destination it is.
    defs: u32,
    /// Writes through a projection that does not start with a `Deref`.
    proj_defs: u32,
    /// Whether a reference to the local itself is taken.
    bare_borrowed: bool,
    /// Whether a `Drop` terminator names the local (bare).
    dropped: bool,
}

/// The pre-pass results shared by every construction pass.
struct Analysis {
    uses: Vec<LocalUse>,
    /// The locals that are cells before any demotion, with whether each is boxed.
    cells: BTreeSet<LocalId>,
    boxed: BTreeSet<LocalId>,
    /// Indirect `(local, variant, field)` places that are both borrowed (or have a sub-place
    /// borrowed, or their enclosing local borrowed) and overwritten as a single field: must
    /// overwrite in place instead of rebinding the JS property so synthetic addresses stay stable.
    identity_preserved_fields: BTreeSet<(LocalId, Option<u32>, u32)>,
    /// Indirect bare locals that are borrowed and assigned more than once: subsequent writes
    /// overwrite in place so synthetic addresses stay stable.
    identity_preserved_locals: BTreeSet<LocalId>,
    /// Where the locals assembled field by field need a fresh container.
    assembly: super::assembly::Assembly,
    /// `(pointee, mutable)` to a reference type in the table, for synthetic views. Built on first
    /// use: it walks the whole crate-scope table and most bodies never need it.
    references: std::cell::OnceCell<BTreeMap<(TypeId, bool), TypeId>>,
    /// The `caller_location` parameter type, when the body takes one and the table has it.
    location_ty: Option<TypeId>,
    /// The id of `"copy_nonoverlapping"` in the interns, if interned (looked up on first use).
    copy_nonoverlapping: std::cell::OnceCell<Option<StrId>>,
}

/// First non-`Deref` field projection `(downcast, field, field_ty)` on `place`, if any.
fn leading_field(place: &Place) -> Option<(Option<u32>, u32, TypeId)> {
    let mut downcast = None;
    for projection in &place.projection {
        match projection {
            Projection::Downcast { variant } => downcast = Some(*variant),
            Projection::OpaqueCast(_) | Projection::UnwrapUnsafeBinder(_) => {}
            Projection::Field { field, ty } => return Some((downcast, *field, *ty)),
            _ => return None,
        }
    }
    None
}

impl Analysis {
    fn of(body: &Body, fn_body: &FnBody, table: &TypeTable, interns: &Interns) -> Analysis {
        let locals = &fn_body.locals;
        let blocks = &fn_body.blocks;
        let mut uses = vec![LocalUse::default(); locals.len()];
        let mut borrowed_indirect_locals: BTreeSet<LocalId> = BTreeSet::new();
        let mut borrowed_indirect_fields: BTreeSet<(LocalId, Option<u32>, u32)> = BTreeSet::new();
        let mut written_single_indirect_fields: BTreeSet<(LocalId, Option<u32>, u32)> =
            BTreeSet::new();
        let mut record_place = |uses: &mut Vec<LocalUse>,
                                place: &Place,
                                borrow: bool,
                                write: bool| {
            let Some(slot) = uses.get_mut(place.local.0 as usize) else {
                return;
            };
            if write {
                if place.projection.is_empty() {
                    slot.defs += 1;
                } else if !matches!(place.projection.first(), Some(Projection::Deref)) {
                    slot.proj_defs += 1;
                    let (downcast, field) = single_field(&place.projection);
                    if let Some(field) = field {
                        if table.is_indirect(place.ty) {
                            written_single_indirect_fields.insert((place.local, downcast, field));
                        }
                    }
                }
            }
            if borrow {
                if names_the_local(place, locals, table) {
                    slot.bare_borrowed = true;
                    if let Some(local) = locals.get(place.local) {
                        if table.is_indirect(local.ty) {
                            borrowed_indirect_locals.insert(place.local);
                        }
                    }
                }
                if let Some((downcast, field, field_ty)) = leading_field(place) {
                    if table.is_indirect(field_ty) {
                        borrowed_indirect_fields.insert((place.local, downcast, field));
                    }
                }
            }
        };
        for block in blocks {
            for statement in &block.statements {
                match &statement.kind {
                    StatementKind::Assign { destination, value } => {
                        record_place(&mut uses, destination, false, true);
                        match value {
                            Rvalue::Reference { place, .. }
                            | Rvalue::RawPointer { place, .. }
                            | Rvalue::Reborrow { place, .. } => {
                                record_place(&mut uses, place, true, false);
                            }
                            _ => {}
                        }
                    }
                    StatementKind::SetDiscriminant { place, .. } => {
                        record_place(&mut uses, place, !place.projection.is_empty(), true);
                    }
                    _ => {}
                }
            }
            match &block.terminator {
                Terminator::Call(call) => record_place(&mut uses, &call.destination, false, true),
                Terminator::Drop { place, glue, .. } => {
                    if place.projection.is_empty() {
                        if let Some(slot) = uses.get_mut(place.local.0 as usize) {
                            slot.dropped = true;
                        }
                    }
                    if !matches!(glue, crate::jir::semantic::DropGlue::None) {
                        record_place(&mut uses, place, true, false);
                    }
                }
                _ => {}
            }
        }
        let identity_preserved_fields: BTreeSet<(LocalId, Option<u32>, u32)> =
            written_single_indirect_fields
                .into_iter()
                .filter(|key| {
                    borrowed_indirect_fields.contains(key)
                        || borrowed_indirect_locals.contains(&key.0)
                })
                .collect();
        let identity_preserved_locals: BTreeSet<LocalId> = borrowed_indirect_locals
            .into_iter()
            .filter(|local| {
                let Some(decl) = locals.get(*local) else {
                    return false;
                };
                uses[local.0 as usize].defs + u32::from(decl.role == LocalRole::Argument) > 1
                    && !table.is_zst(decl.ty)
                    && matches!(
                        table.get(table.peeled(decl.ty)).map(|d| &d.kind),
                        Some(
                            TypeKind::Adt {
                                kind: AdtKind::Struct { .. },
                                ..
                            } | TypeKind::Tuple(_)
                                | TypeKind::Array { .. }
                        )
                    )
            })
            .collect();
        let mut cells = BTreeSet::new();
        let mut boxed = BTreeSet::new();
        // A local assembled in place needs its container made at points SSA values cannot
        // express (`assembly.rs`), so it is storage: a cell, allocated again at each point.
        let assembly = super::assembly::Assembly::of(body, table);
        cells.extend(assembly.locals());
        for (local_id, local) in locals.iter_enumerated() {
            let use_ = uses[local_id.0 as usize];
            let is_arg = local.role == LocalRole::Argument;
            if use_.bare_borrowed && !table.is_indirect(local.ty) {
                cells.insert(local_id);
                boxed.insert(local_id);
            } else if use_.proj_defs > 0 && use_.defs == 0 && !is_arg {
                cells.insert(local_id);
            }
        }
        let location_ty = if fn_body.signature.abi.caller_location {
            location_type(blocks, table, interns)
        } else {
            None
        };
        Analysis {
            uses,
            cells,
            boxed,
            identity_preserved_fields,
            identity_preserved_locals,
            assembly,
            references: std::cell::OnceCell::new(),
            location_ty,
            copy_nonoverlapping: std::cell::OnceCell::new(),
        }
    }

    fn references(&self, table: &TypeTable) -> &BTreeMap<(TypeId, bool), TypeId> {
        self.references.get_or_init(|| {
            let mut references = BTreeMap::new();
            for descriptor in table.descriptors() {
                if let TypeKind::Reference { pointee, mutable } = descriptor.kind {
                    references
                        .entry((pointee, mutable))
                        .or_insert(descriptor.id);
                }
            }
            references
        })
    }

    fn copy_nonoverlapping(&self, interns: &Interns) -> Option<StrId> {
        *self
            .copy_nonoverlapping
            .get_or_init(|| interns.str_id("copy_nonoverlapping"))
    }
}

/// Whether a place still names its local: every projection on it produces no JavaScript at all
/// (v1 `uses.rs` `names_the_local`).
fn names_the_local(place: &Place, locals: &LocalTable, table: &TypeTable) -> bool {
    let Some(local) = locals.get(place.local) else {
        return false;
    };
    let mut ty = local.ty;
    let mut variant: Option<u32> = None;
    for projection in &place.projection {
        match projection {
            Projection::Downcast { variant: v, .. } => variant = Some(*v),
            Projection::OpaqueCast(next) | Projection::UnwrapUnsafeBinder(next) => {
                ty = *next;
                variant = None;
            }
            Projection::Field {
                field,
                ty: field_ty,
            } => {
                let transparent = table
                    .field(ty, variant, *field)
                    .is_some_and(|f| f.key == rcgjs_object::jir::types::FieldKey::Transparent);
                if !transparent && table.transparent_field(ty).is_none() && !table.is_zst(ty) {
                    return false;
                }
                ty = *field_ty;
                variant = None;
            }
            _ => return false,
        }
    }
    true
}

/// The type of the trailing caller `Location` parameter: the result type of a `caller_location`
/// intrinsic in the body, else the one reference-to-`Location` type the table describes.
fn location_type(blocks: &BlockTable, table: &TypeTable, interns: &Interns) -> Option<TypeId> {
    for block in blocks {
        let Terminator::Call(call) = &block.terminator else {
            continue;
        };
        if let Callee::Intrinsic { name, .. } = &call.callee {
            if interns.str(*name) == Some("caller_location") {
                return Some(call.destination.ty);
            }
        }
    }
    let is_location = |ty: TypeId| {
        let descriptor = table.get(ty)?;
        let TypeKind::Adt {
            kind: AdtKind::Struct { name, fields },
            ..
        } = &descriptor.kind
        else {
            return None;
        };
        if interns.str(*name) != Some("Location") || fields.len() != 3 {
            return None;
        }
        let file = table.get(fields[0].ty)?;
        let TypeKind::Reference { pointee, .. } = file.kind else {
            return None;
        };
        if !matches!(table.get(pointee)?.kind, TypeKind::Str) {
            return None;
        }
        for field in &fields[1..] {
            if !matches!(
                table.get(field.ty)?.kind,
                TypeKind::Integer {
                    signed: false,
                    width: IntWidth::W32,
                }
            ) {
                return None;
            }
        }
        Some(())
    };
    table
        .descriptors()
        .iter()
        .find(|descriptor| match descriptor.kind {
            TypeKind::Reference {
                pointee,
                mutable: false,
            } => is_location(pointee).is_some(),
            _ => false,
        })
        .map(|descriptor| descriptor.id)
}

// -------------------------------------------------------------------------------------------
// The construction pass
// -------------------------------------------------------------------------------------------

/// Typed index into the SSA builder's block table (source JIR-S blocks `0..blocks.len()`
/// followed by appended private normal-return blocks for protected `Invoke` terminators).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct SsaBlockId(u32);

impl SsaBlockId {
    const ENTRY: Self = Self(0);

    #[inline]
    const fn from_source(block: BlockId) -> Self {
        Self(block.0)
    }

    #[inline]
    const fn to_rblock(self) -> RBlockId {
        RBlockId(self.0)
    }

    #[inline]
    fn as_source(self, source_count: usize) -> Option<BlockId> {
        ((self.0 as usize) < source_count).then_some(BlockId(self.0))
    }
}

impl Idx for SsaBlockId {
    #[inline]
    fn new(idx: usize) -> Self {
        Self(idx as u32)
    }

    #[inline]
    fn index(self) -> usize {
        self.0 as usize
    }
}

/// Configuration flags for one SSA construction pass.
#[derive(Clone, Copy, Debug)]
struct BuildFlags {
    /// Whether `Move` ops are emitted this pass.
    moves: bool,
    /// Whether `RuntimeCheck` switches take their decided edge (see [`build_with`]).
    fold_runtime_checks: bool,
}

/// How a MIR local is carried.
#[derive(Clone, Copy, Debug)]
enum LocalKind {
    Value,
    Cell(CellId),
}

/// Lifecycle state of a block parameter under construction (Braun's phi).
///
/// Replaces the split `Param::removed: bool` + `Builder::replaced: BTreeMap` pair so a removed
/// parameter always carries its replacement value and a live parameter always owns its operand
/// slots.
#[derive(Clone, Debug)]
enum ParamState {
    /// Active parameter whose operands correspond to the block's predecessor list (`None` until
    /// sealed).
    Live { operands: Vec<Option<ValueId>> },
    /// Trivial parameter eliminated and forwarded to `replacement`.
    Replaced(ValueId),
}

/// A block parameter under construction (Braun's phi).
#[derive(Clone, Debug)]
struct Param {
    block: SsaBlockId,
    local: LocalId,
    state: ParamState,
}

impl Param {
    #[inline]
    fn is_live(&self) -> bool {
        matches!(self.state, ParamState::Live { .. })
    }

    #[inline]
    fn replacement(&self) -> Option<ValueId> {
        match self.state {
            ParamState::Live { .. } => None,
            ParamState::Replaced(value) => Some(value),
        }
    }
}

/// The shape of a block's terminator before its edge arguments are known.
#[derive(Clone, Debug)]
enum TermShape {
    Goto(SsaBlockId),
    Invoke {
        op: Box<InvokeOp>,
        normal: SsaBlockId,
        unwind: SsaBlockId,
    },
    Switch {
        scrut: ValueId,
        scrut_ty: TypeId,
        cases: Vec<(u128, SsaBlockId)>,
        default: SsaBlockId,
    },
    Return(Option<ValueId>),
    Unreachable,
    Throw,
}

struct Builder<'a> {
    fn_body: &'a FnBody,
    locals: &'a LocalTable,
    blocks: &'a BlockTable,
    origins: Option<&'a OriginTable>,
    table: &'a TypeTable,
    interns: &'a Interns,
    analysis: &'a Analysis,
    fb: FuncBuilder,
    kinds: Vec<LocalKind>,
    /// Whether `Move` ops are emitted this pass.
    moves: bool,
    /// Whether `RuntimeCheck` switches take their decided edge (see [`build_with`]).
    fold: bool,
    /// The locals whose read found no definition: demoted to cells for the next pass.
    undefined: BTreeSet<LocalId>,
    /// `current_def[local][block]`.
    current_def: Vec<IndexVec<SsaBlockId, Option<ValueId>>>,
    /// A private normal successor for each protected source terminator.
    normal_blocks: IndexVec<BlockId, Option<SsaBlockId>>,
    /// The invoking source block of each appended normal successor.
    normal_sources: Vec<BlockId>,
    /// Protected call results, assigned to their destination only in the normal successor.
    call_results: IndexVec<BlockId, Option<ValueId>>,
    successors: IndexVec<SsaBlockId, Vec<SsaBlockId>>,
    /// The reachable blocks in reverse postorder.
    order: Vec<SsaBlockId>,
    reachable: IndexVec<SsaBlockId, bool>,
    preds: IndexVec<SsaBlockId, Vec<SsaBlockId>>,
    sealed: IndexVec<SsaBlockId, bool>,
    filled: IndexVec<SsaBlockId, bool>,
    /// The incomplete parameters of an unsealed block.
    incomplete: IndexVec<SsaBlockId, Vec<ValueId>>,
    params: BTreeMap<ValueId, Param>,
    /// Parameters that read a given value as an operand (for the trivial-phi cascade).
    param_users: BTreeMap<ValueId, Vec<ValueId>>,
    /// The terminator shape of each filled block.
    terms: IndexVec<SsaBlockId, Option<TermShape>>,
    /// The block being filled and the origin of the statement being lowered.
    block: SsaBlockId,
    origin: OriginId,
    /// Positional statement origin: the index of the first statement of each source block.
    statement_base: IndexVec<BlockId, usize>,
    /// The values that hold a whole local's definition, with the local (for `ValueDef::origin`):
    /// the first local a value defined, or the first with a user name.
    local_of_value: BTreeMap<ValueId, LocalId>,
    /// Values created by `OpKind::Uninit` (may lower to `undefined`, unsafe to overwrite in place).
    uninit_values: BTreeSet<ValueId>,
}

impl<'a> Builder<'a> {
    fn new(
        fn_body: &'a FnBody,
        origins: Option<&'a OriginTable>,
        table: &'a TypeTable,
        interns: &'a Interns,
        analysis: &'a Analysis,
        cells: &BTreeSet<LocalId>,
        flags: BuildFlags,
    ) -> Self {
        let BuildFlags {
            moves,
            fold_runtime_checks: fold,
        } = flags;
        let locals = &fn_body.locals;
        let blocks = &fn_body.blocks;
        let mut successors: IndexVec<SsaBlockId, Vec<SsaBlockId>> = blocks
            .iter()
            .map(|block| {
                block_successors(&block.terminator, fold)
                    .into_iter()
                    .map(SsaBlockId::from_source)
                    .collect()
            })
            .collect();
        let mut normal_blocks: IndexVec<BlockId, Option<SsaBlockId>> =
            IndexVec::from_elem(None, blocks.len());
        let mut normal_sources: Vec<BlockId> = Vec::new();
        for (src_id, block) in blocks.iter_enumerated() {
            if let Some(unwind) = cleanup_target(&block.terminator) {
                let normal = SsaBlockId::new(successors.len());
                normal_blocks[src_id] = Some(normal);
                normal_sources.push(src_id);
                let src_ssa = SsaBlockId::from_source(src_id);
                let normal_edges = std::mem::replace(
                    &mut successors[src_ssa],
                    vec![normal, SsaBlockId::from_source(unwind)],
                );
                successors.push(normal_edges);
            }
        }
        let n = successors.len();
        let Cfg {
            order,
            reachable,
            preds,
        } = cfg(&successors);
        let mut fb = FuncBuilder::new(fn_body.item, fn_body.signature.clone());
        // Source blocks keep their numbers. Appended normal blocks isolate call-result writes
        // from cleanup paths, even when the original normal target has other predecessors.
        for _ in 1..n {
            fb.block();
        }
        let mut kinds = Vec::with_capacity(locals.len());
        for (local_id, local) in locals.iter_enumerated() {
            if cells.contains(&local_id) {
                let origin = origins
                    .and_then(|origins| origins.locals.get(local_id).copied())
                    .unwrap_or(NO_ORIGIN);
                let boxed = analysis.boxed.contains(&local_id);
                kinds.push(LocalKind::Cell(fb.cell(local.ty, boxed, origin)));
            } else {
                kinds.push(LocalKind::Value);
            }
        }
        let mut statement_base: IndexVec<BlockId, usize> = IndexVec::with_capacity(blocks.len());
        let mut base = 0;
        for block in blocks {
            statement_base.push(base);
            base += block.statements.len();
        }
        Builder {
            fn_body,
            locals,
            blocks,
            origins,
            table,
            interns,
            analysis,
            fb,
            kinds,
            moves,
            fold,
            undefined: BTreeSet::new(),
            current_def: (0..locals.len())
                .map(|_| IndexVec::from_elem(None, n))
                .collect(),
            normal_blocks,
            normal_sources,
            call_results: IndexVec::from_elem(None, blocks.len()),
            successors,
            order,
            reachable,
            preds,
            sealed: IndexVec::from_elem(false, n),
            filled: IndexVec::from_elem(false, n),
            incomplete: IndexVec::from_elem(Vec::new(), n),
            params: BTreeMap::new(),
            param_users: BTreeMap::new(),
            terms: IndexVec::from_elem(None, n),
            block: SsaBlockId::ENTRY,
            origin: NO_ORIGIN,
            statement_base,
            local_of_value: BTreeMap::new(),
            uninit_values: BTreeSet::new(),
        }
    }

    // -- origins ------------------------------------------------------------------------------

    fn statement_origin(&self, block: BlockId, index: usize) -> OriginId {
        self.origins
            .and_then(|origins| {
                origins
                    .statements
                    .get(self.statement_base[block] + index)
                    .copied()
            })
            .unwrap_or(NO_ORIGIN)
    }

    fn terminator_origin(&self, block: BlockId) -> OriginId {
        self.origins
            .and_then(|origins| origins.terminators.get(block).copied())
            .unwrap_or(NO_ORIGIN)
    }

    fn local_origin(&self, local: LocalId) -> OriginId {
        self.origins
            .and_then(|origins| origins.locals.get(local).copied())
            .unwrap_or(NO_ORIGIN)
    }

    fn local_ty(&self, local: LocalId) -> TypeId {
        self.locals[local].ty
    }

    fn rblock(&self) -> RBlockId {
        self.block.to_rblock()
    }

    fn current_source_block(&self) -> BlockId {
        self.block
            .as_source(self.blocks.len())
            .expect("current block must be a source JIR-S block")
    }

    // -- values -------------------------------------------------------------------------------

    /// Pushes an op defining a value of `ty` in the current block.
    fn op(&mut self, kind: OpKind, ty: TypeId) -> ValueId {
        let is_unit = matches!(kind, OpKind::Const(ConstTree::Unit));
        let block = self.rblock();
        let v = self.fb.op(block, kind, ty, self.origin);
        if is_unit {
            self.uninit_values.insert(v);
        }
        v
    }

    fn effect(&mut self, kind: OpKind) {
        let block = self.rblock();
        self.fb.effect(block, kind, self.origin);
    }

    fn ty_of(&self, v: ValueId) -> TypeId {
        self.fb.func().values[v].ty
    }

    // -- Braun's algorithm --------------------------------------------------------------------

    fn write_local(&mut self, local: LocalId, block: SsaBlockId, value: ValueId) {
        self.current_def[local.0 as usize][block] = Some(value);
        match self.local_of_value.get(&value) {
            Some(existing) if *existing == local => {}
            Some(existing) if self.has_user_name(*existing) || !self.has_user_name(local) => {}
            _ => {
                self.local_of_value.insert(value, local);
            }
        }
    }

    fn has_user_name(&self, local: LocalId) -> bool {
        self.origins.is_some_and(|origins| {
            origins
                .locals
                .get(local)
                .and_then(|id| origins.origin(*id))
                .is_some_and(|origin| origin.local_name.is_some())
        })
    }

    /// The reaching definition of `local` at the end of the statements lowered so far in
    /// `block`, or `None` when no definition reaches (recorded for demotion by the caller).
    ///
    /// Braun's `readVariable`/`readVariableRecursive`, with the walk up a chain of single-
    /// predecessor blocks turned into a loop: a body can be hundreds of blocks deep, and the
    /// recursion is only needed where predecessors merge.
    fn read_variable(&mut self, local: LocalId, block: SsaBlockId) -> Option<ValueId> {
        // The blocks passed on the way up, to memoize the answer on the way back down.
        let mut path: Vec<SsaBlockId> = Vec::new();
        let mut current = block;
        let found: Option<ValueId> = loop {
            if let Some(value) = self.current_def[local.0 as usize][current] {
                break Some(self.resolve(value));
            }
            if !self.sealed[current] {
                // The block's predecessors are not all known yet: an incomplete parameter.
                let param = self.new_param(local, current);
                self.incomplete[current].push(param);
                self.write_local(local, current, param);
                break Some(param);
            }
            match self.preds[current].as_slice() {
                // The entry, or a block nothing reaches: no definition.
                [] => break None,
                [pred] => {
                    path.push(current);
                    current = *pred;
                }
                _ => {
                    let param = self.new_param(local, current);
                    self.write_local(local, current, param);
                    match self.add_param_operands(param) {
                        Some(value) => {
                            self.write_local(local, current, value);
                            break Some(value);
                        }
                        None => break None,
                    }
                }
            }
        };
        let value = found?;
        for block in path {
            self.write_local(local, block, value);
        }
        Some(value)
    }

    fn new_param(&mut self, local: LocalId, block: SsaBlockId) -> ValueId {
        let ty = self.local_ty(local);
        let origin = self.local_origin(local);
        let param = self.fb.block_param(block.to_rblock(), ty, origin);
        let count = self.preds[block].len();
        self.params.insert(
            param,
            Param {
                block,
                local,
                state: ParamState::Live {
                    operands: vec![None; count],
                },
            },
        );
        self.local_of_value.insert(param, local);
        param
    }

    /// Reads the parameter's local in every predecessor. `None` when one predecessor has no
    /// definition (the local gets demoted; the parameter stays as a placeholder in a pass whose
    /// result is discarded).
    fn add_param_operands(&mut self, param: ValueId) -> Option<ValueId> {
        let (local, block) = {
            let info = &self.params[&param];
            (info.local, info.block)
        };
        let preds = self.preds[block].clone();
        let mut undefined = false;
        for (index, pred) in preds.iter().enumerate() {
            match self.read_variable(local, *pred) {
                Some(value) => {
                    // Reading a predecessor can recursively remove a parameter. Register
                    // this use on its surviving value so later simplifications notify us.
                    let value = self.resolve(value);
                    if let Some(Param {
                        state: ParamState::Live { operands },
                        ..
                    }) = self.params.get_mut(&param)
                    {
                        operands[index] = Some(value);
                    }
                    self.param_users.entry(value).or_default().push(param);
                }
                None => {
                    undefined = true;
                    self.undefined.insert(local);
                }
            }
        }
        if undefined {
            return None;
        }
        Some(self.try_remove_trivial(param))
    }

    /// Braun's `tryRemoveTrivialPhi`: a parameter whose operands are all itself or one other
    /// value is that value.
    fn try_remove_trivial(&mut self, param: ValueId) -> ValueId {
        let operands: Vec<ValueId> = match &self.params[&param].state {
            ParamState::Live { operands } => operands
                .iter()
                .flatten()
                .map(|v| self.resolve(*v))
                .collect(),
            ParamState::Replaced(rep) => return self.resolve(*rep),
        };
        let mut same: Option<ValueId> = None;
        for operand in operands {
            if Some(operand) == same || operand == param {
                continue;
            }
            if same.is_some() {
                // Two distinct operands: not trivial.
                return param;
            }
            same = Some(operand);
        }
        let Some(same) = same else {
            // Only itself: unreachable in a well-formed body; keep the parameter.
            return param;
        };
        if let Some(info) = self.params.get_mut(&param) {
            info.state = ParamState::Replaced(same);
        }
        // Every parameter that used this one may have become trivial.
        let users = self.param_users.remove(&param).unwrap_or_default();
        for user in users {
            if user == param {
                continue;
            }
            if self.params.get(&user).is_some_and(Param::is_live) {
                self.param_users.entry(same).or_default().push(user);
                self.try_remove_trivial(user);
            }
        }
        same
    }

    /// Follows the replacement chain of a removed parameter.
    fn resolve(&self, mut value: ValueId) -> ValueId {
        let mut steps = 0;
        while let Some(next) = self.params.get(&value).and_then(Param::replacement) {
            value = next;
            steps += 1;
            if steps > self.params.len() {
                break;
            }
        }
        value
    }

    fn seal(&mut self, block: SsaBlockId) {
        if self.sealed[block] {
            return;
        }
        let incomplete = std::mem::take(&mut self.incomplete[block]);
        for param in incomplete {
            let _ = self.add_param_operands(param);
        }
        self.sealed[block] = true;
    }

    // -- the pass -----------------------------------------------------------------------------

    fn run(&mut self) -> Result<(), Decline> {
        self.entry_prelude()?;
        // The entry has no predecessors: sealed from the start.
        self.seal(SsaBlockId::ENTRY);
        let order = self.order.clone();
        for block in order {
            self.fill(block)?;
            self.filled[block] = true;
            // Seal every successor whose predecessors are now all filled.
            let successors = self.successors[block].clone();
            for successor in successors {
                if !self.reachable[successor] || self.sealed[successor] {
                    continue;
                }
                if self.preds[successor].iter().all(|pred| self.filled[*pred]) {
                    self.seal(successor);
                }
            }
        }
        // Whatever is left unsealed (a loop whose back edge comes from an unreachable block, or
        // an ordering the successor scan missed) is sealed now that everything is filled.
        for block in self.successors.indices() {
            if self.reachable[block] {
                self.seal(block);
            }
        }
        Ok(())
    }

    /// Parameters, cells, and the spread tuple: what the entry block runs before its statements.
    fn entry_prelude(&mut self) -> Result<(), Decline> {
        self.block = SsaBlockId::ENTRY;
        self.origin = self
            .origins
            .and_then(|origins| origins.terminators.first().copied())
            .unwrap_or(NO_ORIGIN);
        let spread = self.fn_body.signature.abi.spread;
        let mut param_values: Vec<(LocalId, ValueId)> = Vec::new();
        for (local_id, local) in self.locals.iter_enumerated() {
            if local.role != LocalRole::Argument {
                continue;
            }
            let origin = self.local_origin(local_id);
            if let Some(spread) = spread.filter(|spread| spread.local == local_id) {
                let TypeKind::Tuple(elements) = self
                    .table
                    .get(local.ty)
                    .map(|descriptor| descriptor.kind.clone())
                    .unwrap_or(TypeKind::Opaque)
                else {
                    return Err(decline(
                        OpClass::Call,
                        "rust-call spread argument is not a tuple",
                    ));
                };
                if elements.len() != usize::from(spread.arity) {
                    return Err(decline(
                        OpClass::Call,
                        "rust-call spread arity differs from the tuple",
                    ));
                }
                let fields: Vec<ValueId> = elements
                    .iter()
                    .map(|element| self.fb.param(*element, origin))
                    .collect();
                let tuple = self.op(
                    OpKind::Aggregate {
                        ty: local.ty,
                        variant: 0,
                        active_field: None,
                        fields,
                    },
                    local.ty,
                );
                param_values.push((local_id, tuple));
            } else {
                let value = self.fb.param(local.ty, origin);
                param_values.push((local_id, value));
            }
        }
        if self.fn_body.signature.abi.caller_location {
            // The `Location` type is in the table only when some call site in the object spelled
            // a location; a body that merely forwards its own has nothing to name the parameter's
            // type with, and the lowering never reads it (the parameter is `$loc` by position),
            // so the signature's result type stands in.
            let location_ty = self
                .analysis
                .location_ty
                .unwrap_or(self.fn_body.signature.result);
            self.fb.param(location_ty, NO_ORIGIN);
        }
        // Every cell exists from the entry on, so every use is dominated by its allocation.
        let cells: Vec<(LocalId, CellId)> = self
            .kinds
            .iter()
            .enumerate()
            .filter_map(|(index, kind)| match kind {
                LocalKind::Cell(cell) => Some((LocalId(index as u32), *cell)),
                LocalKind::Value => None,
            })
            .collect();
        for (local, cell) in &cells {
            self.origin = self.local_origin(*local);
            self.effect(OpKind::CellAlloc(*cell));
        }
        for (local, value) in param_values {
            match self.kinds[local.0 as usize] {
                LocalKind::Value => self.write_local(local, SsaBlockId::ENTRY, value),
                LocalKind::Cell(cell) => {
                    self.origin = self.local_origin(local);
                    self.effect(OpKind::CellStore { cell, v: value });
                }
            }
        }
        Ok(())
    }

    fn fill(&mut self, block: SsaBlockId) -> Result<(), Decline> {
        self.block = block;
        let Some(src_block) = block.as_source(self.blocks.len()) else {
            return self.fill_normal(block);
        };
        let data = &self.blocks[src_block];
        for (index, statement) in data.statements.iter().enumerate() {
            self.origin = self.statement_origin(src_block, index);
            self.statement(&statement.kind)?;
            if let Some(locals) = self
                .analysis
                .assembly
                .after_statement
                .get(&(src_block, index))
            {
                self.fresh_storage(locals);
            }
        }
        self.origin = self.terminator_origin(src_block);
        let shape = self.terminator(&data.terminator)?;
        self.terms[block] = Some(shape);
        Ok(())
    }

    fn fill_normal(&mut self, block: SsaBlockId) -> Result<(), Decline> {
        let source = self.normal_sources[block.index() - self.blocks.len()];
        self.origin = self.terminator_origin(source);
        let terminator = &self.blocks[source].terminator;
        let target = match terminator {
            Terminator::Call(call) => {
                if let Some(value) = self.call_results[source] {
                    self.write_place(&call.destination, value)?;
                } else if call.target.is_some()
                    && (!self.table.is_zst(call.destination.ty)
                        || call.destination.projection.is_empty())
                {
                    let unit = self.op(OpKind::Const(ConstTree::Unit), call.destination.ty);
                    self.write_place(&call.destination, unit)?;
                }
                if let Some(locals) = self.analysis.assembly.after_call.get(&source) {
                    self.fresh_storage(locals);
                }
                call.target
            }
            Terminator::Drop { target, .. } | Terminator::Assert { target, .. } => Some(*target),
            _ => unreachable!("a private normal block belongs to a call, drop, or assert"),
        };
        self.terms[block] = Some(match target {
            Some(target) => TermShape::Goto(SsaBlockId::from_source(target)),
            None => TermShape::Unreachable,
        });
        Ok(())
    }

    /// Gives each local assembled in place fresh storage where `assembly.rs` found its storage
    /// starting over with a field write to follow: its `StorageLive`, or the statement or call that
    /// moved it out. The emitter spells the alloc as the local's empty container.
    fn fresh_storage(&mut self, locals: &[LocalId]) {
        let origin = self.origin;
        for local in locals {
            if let LocalKind::Cell(cell) = self.kinds[local.0 as usize] {
                self.origin = self.local_origin(*local);
                self.effect(OpKind::CellAlloc(cell));
            }
        }
        self.origin = origin;
    }

    // -- reading and writing locals -----------------------------------------------------------

    /// The value of a bare local at this point: the reaching definition, or a load of its cell.
    fn read_local(&mut self, local: LocalId) -> ValueId {
        match self.kinds[local.0 as usize] {
            LocalKind::Cell(cell) => {
                let ty = self.local_ty(local);
                self.op(OpKind::CellLoad(cell), ty)
            }
            LocalKind::Value => match self.read_variable(local, self.block) {
                Some(value) => value,
                None => {
                    self.undefined.insert(local);
                    // A placeholder so the pass can go on; its result is discarded.
                    let ty = self.local_ty(local);
                    let origin = self.local_origin(local);
                    self.fb.value(ty, origin)
                }
            },
        }
    }

    fn write_bare_local(&mut self, local: LocalId, value: ValueId) {
        match self.kinds[local.0 as usize] {
            LocalKind::Cell(cell) => self.effect(OpKind::CellStore { cell, v: value }),
            LocalKind::Value => {
                if self.analysis.identity_preserved_locals.contains(&local)
                    && !self.uninit_values.contains(&value)
                {
                    let prev = if self.sealed[self.block] {
                        self.read_variable(local, self.block)
                    } else {
                        self.current_def[local.0 as usize][self.block]
                    };
                    if let Some(prev) = prev {
                        if !self.uninit_values.contains(&prev) {
                            let ty = self.local_ty(local);
                            if let Ok(view_ty) = self.view_ty(ty, true) {
                                let view = self.op(
                                    OpKind::BorrowView {
                                        root: Root::Value(prev),
                                        path: Vec::new(),
                                        mutable: true,
                                    },
                                    view_ty,
                                );
                                self.effect(OpKind::StoreThrough {
                                    ptr: view,
                                    v: value,
                                });
                                return;
                            }
                        }
                    }
                }
                self.write_local(local, self.block, value);
            }
        }
    }

    // -- places -------------------------------------------------------------------------------

    /// Whether a value of `ty` can be read whole (its layout has a size).
    fn is_sized(&self, ty: TypeId) -> bool {
        self.table
            .get(ty)
            .is_some_and(|descriptor| descriptor.layout.size().is_some())
    }

    /// The type of a synthetic view of a place of type `ty`: a reference type from the table, or
    /// the place's own type when its peeled kind is not a pointer.
    fn view_ty(&self, ty: TypeId, mutable: bool) -> Result<TypeId, Decline> {
        let references = self.analysis.references(self.table);
        if let Some(reference) = references
            .get(&(ty, mutable))
            .or_else(|| references.get(&(ty, !mutable)))
        {
            return Ok(*reference);
        }
        if placeholder_view_ok(self.table, ty) {
            return Ok(ty);
        }
        // A pointer-typed place with no reference type in the table: the view is consumed by the
        // op right after it and its type is never inspected (`plan.rs`, "Synthetic views"), so
        // any non-pointer type of the table stands in. Deterministic: the first that qualifies.
        let stand_in = std::iter::once(self.fn_body.signature.result)
            .chain(self.fn_body.signature.arguments.iter().copied())
            .chain(self.table.ids())
            .find(|candidate| placeholder_view_ok(self.table, *candidate));
        stand_in.ok_or_else(|| {
            decline(
                OpClass::Place,
                "element access of a pointer-typed place with no non-pointer type to stand in",
            )
        })
    }

    fn proj_of(&mut self, projection: &Projection) -> Option<Proj> {
        Some(match projection {
            Projection::Deref => Proj::Deref,
            Projection::Field { field, ty } => Proj::Field {
                field: *field,
                ty: *ty,
            },
            Projection::Index(local) => Proj::Index(self.read_local(*local)),
            Projection::ConstantIndex {
                offset,
                min_length,
                from_end,
            } => Proj::ConstantIndex {
                offset: *offset,
                min_length: *min_length,
                from_end: *from_end,
            },
            Projection::Subslice { from, to, from_end } => Proj::Subslice {
                from: *from,
                to: *to,
                from_end: *from_end,
            },
            Projection::Downcast { variant } => Proj::Downcast { variant: *variant },
            Projection::OpaqueCast(_) | Projection::UnwrapUnsafeBinder(_) => return None,
        })
    }

    /// The root of a place: its local as a value or a cell.
    fn root_of(&mut self, local: LocalId) -> Root {
        match self.kinds[local.0 as usize] {
            LocalKind::Cell(cell) => Root::Cell(cell),
            LocalKind::Value => Root::Value(self.read_local(local)),
        }
    }

    /// The whole place path as JIR-R projections, for a borrow or a drop.
    fn full_path(&mut self, place: &Place) -> Vec<Proj> {
        let mut path = Vec::with_capacity(place.projection.len());
        for projection in &place.projection {
            if let Some(proj) = self.proj_of(projection) {
                path.push(proj);
            }
        }
        path
    }

    /// Reads a place as a value (no clone: the caller adds `Copy` for a copied operand).
    fn read_place(&mut self, place: &Place) -> Result<ValueId, Decline> {
        if place.projection.is_empty() {
            return Ok(self.read_local(place.local));
        }
        // The value reached so far, its type, and the downcast pending on it.
        let mut cur: Option<ValueId> = None;
        let mut cur_ty = self.local_ty(place.local);
        let mut variant: Option<u32> = None;
        // The root and path of a view under construction, once a step needs one.
        let root: Root;
        let mut pending: Vec<Proj> = Vec::new();
        match self.kinds[place.local.0 as usize] {
            LocalKind::Cell(cell) => root = Root::Cell(cell),
            LocalKind::Value => {
                let value = self.read_local(place.local);
                cur = Some(value);
                root = Root::Value(value);
            }
        }
        // A cell whose whole value is asked for through field projections is loaded first.
        let mut cell_root = matches!(root, Root::Cell(_));
        for (index, projection) in place.projection.iter().enumerate() {
            let simple = pending.is_empty();
            match projection {
                Projection::Field { field, ty } if simple => {
                    if cell_root {
                        let Root::Cell(cell) = root else {
                            unreachable!("cell root")
                        };
                        cur = Some(self.op(OpKind::CellLoad(cell), cur_ty));
                        cell_root = false;
                    }
                    let base = cur.expect("a value or a loaded cell");
                    cur = Some(self.op(
                        OpKind::Field {
                            base,
                            variant,
                            field: *field,
                        },
                        *ty,
                    ));
                    cur_ty = *ty;
                    variant = None;
                }
                Projection::Downcast { variant: v } if simple => variant = Some(*v),
                Projection::OpaqueCast(ty) | Projection::UnwrapUnsafeBinder(ty) => {
                    cur_ty = *ty;
                }
                Projection::Deref if simple && !cell_root => {
                    let Some(pointee) = self.table.pointee(cur_ty) else {
                        return Err(decline(OpClass::Place, "deref of a non-pointer type"));
                    };
                    let next_is_element =
                        self.deref_reaches_element(pointee, &place.projection[index + 1..]);
                    if self.is_sized(pointee) && !next_is_element {
                        let base = cur.expect("a pointer value");
                        cur = Some(self.op(OpKind::Deref(base), pointee));
                        cur_ty = pointee;
                        variant = None;
                    } else {
                        pending.push(Proj::Deref);
                    }
                }
                other => {
                    // The view starts here: a pending downcast joins the path.
                    if pending.is_empty() {
                        if let Some(v) = variant.take() {
                            pending.push(Proj::Downcast { variant: v });
                        }
                    }
                    if let Some(proj) = self.proj_of(other) {
                        pending.push(proj);
                    }
                }
            }
        }
        if pending.is_empty() {
            return Ok(match cur {
                Some(value) => value,
                None => {
                    let Root::Cell(cell) = root else {
                        unreachable!("cell root")
                    };
                    self.op(OpKind::CellLoad(cell), cur_ty)
                }
            });
        }
        // The view's root is the value the simple prefix reached, or the cell.
        let view_root = match cur {
            Some(value) if !cell_root => Root::Value(value),
            _ => root,
        };
        let view_ty = self.view_ty(place.ty, false)?;
        let view = self.op(
            OpKind::BorrowView {
                root: view_root,
                path: pending,
                mutable: false,
            },
            view_ty,
        );
        Ok(self.op(OpKind::Deref(view), place.ty))
    }

    /// True when the projections immediately following `Projection::Deref` peel zero or more
    /// transparent non-ZST single-field wrappers directly into an element/subslice projection
    /// (`Index`, `ConstantIndex`, or `Subslice`). Keeping `Proj::Deref` inside the `BorrowView`
    /// avoids emitting a whole-array `OpKind::Deref` before indexing.
    fn deref_reaches_element(&self, mut ty: TypeId, rest: &[Projection]) -> bool {
        let mut variant: Option<u32> = None;
        for proj in rest {
            match proj {
                Projection::Index(_)
                | Projection::ConstantIndex { .. }
                | Projection::Subslice { .. } => return true,
                Projection::OpaqueCast(next_ty) | Projection::UnwrapUnsafeBinder(next_ty) => {
                    ty = *next_ty;
                    variant = None;
                }
                Projection::Downcast { variant: v } => {
                    if self.table.transparent_field(ty).is_none() {
                        return false;
                    }
                    variant = Some(*v);
                }
                Projection::Field { field, ty: next_ty } => {
                    let is_transparent =
                        self.table.field(ty, variant, *field).is_some_and(|f| {
                            f.key == rcgjs_object::jir::types::FieldKey::Transparent
                        }) && !self.table.is_zst(*next_ty);
                    if !is_transparent {
                        return false;
                    }
                    ty = *next_ty;
                    variant = None;
                }
                Projection::Deref => return false,
            }
        }
        false
    }

    /// Writes `value` to a place.
    fn write_place(&mut self, place: &Place, value: ValueId) -> Result<(), Decline> {
        if place.projection.is_empty() {
            self.write_bare_local(place.local, value);
            return Ok(());
        }
        // A single field write on a value: `SetField` on the reaching value's storage.
        let value_root = matches!(self.kinds[place.local.0 as usize], LocalKind::Value);
        // That storage is the local's own only when its copies are values of their own. A copy of
        // a type that does not `needs_clone` is the source value itself (`operand`), so after
        // `let mut b = a` both locals reach one value, and writing `b`'s transparent field in
        // place would rebind `a` too. Such a local is given a value of its own first; a write
        // through a `Deref` lands in the pointee, not here.
        let local_ty = self.local_ty(place.local);
        if value_root
            && !self.table.needs_clone(local_ty)
            && !place
                .projection
                .iter()
                .any(|projection| matches!(projection, Projection::Deref))
        {
            let shared = self.read_local(place.local);
            let own = self.op(OpKind::Copy(shared), local_ty);
            self.write_bare_local(place.local, own);
        }
        let (downcast, field) = single_field(&place.projection);
        if let (true, Some(field)) = (value_root, field) {
            let preserve_identity = self.table.is_indirect(place.ty)
                && self.analysis.identity_preserved_fields.contains(&(
                    place.local,
                    downcast,
                    field,
                ));
            if !preserve_identity {
                let base = self.read_local(place.local);
                self.effect(OpKind::SetField {
                    base,
                    variant: downcast,
                    field,
                    v: value,
                });
                return Ok(());
            }
            if downcast.is_none()
                && !self.table.crosses_transparent_union(place.ty)
                && matches!(
                    self.table.get(self.table.peeled(local_ty)).map(|d| &d.kind),
                    Some(
                        TypeKind::Adt {
                            kind: AdtKind::Struct { .. },
                            ..
                        } | TypeKind::Tuple(_)
                    )
                )
            {
                let base = self.read_local(place.local);
                let cur = self.op(
                    OpKind::Field {
                        base,
                        variant: None,
                        field,
                    },
                    place.ty,
                );
                if let Ok(view_ty) = self.view_ty(place.ty, true) {
                    let view = self.op(
                        OpKind::BorrowView {
                            root: Root::Value(cur),
                            path: Vec::new(),
                            mutable: true,
                        },
                        view_ty,
                    );
                    self.effect(OpKind::StoreThrough {
                        ptr: view,
                        v: value,
                    });
                    return Ok(());
                }
            }
        }
        let root = self.root_of(place.local);
        let path = self.full_path(place);
        let view_ty = match self.view_ty(place.ty, true) {
            Ok(ty) => ty,
            Err(err) => {
                // Field-only paths have the load-modify-store form as a fallback.
                if value_root
                    && path
                        .iter()
                        .all(|proj| matches!(proj, Proj::Field { .. } | Proj::Downcast { .. }))
                {
                    return self.write_field_chain(place, value);
                }
                return Err(err);
            }
        };
        let view = self.op(
            OpKind::BorrowView {
                root,
                path,
                mutable: true,
            },
            view_ty,
        );
        self.effect(OpKind::StoreThrough {
            ptr: view,
            v: value,
        });
        Ok(())
    }

    /// `_3.a.b = v` as `t = Field(_3, a); SetField(t, b, v); SetField(_3, a, t)`: exact under
    /// value semantics without a pointer type.
    fn write_field_chain(&mut self, place: &Place, value: ValueId) -> Result<(), Decline> {
        let root = self.read_local(place.local);
        let mut chain: Vec<(ValueId, Option<u32>, u32)> = Vec::new();
        let mut cur = root;
        let mut variant = None;
        let mut steps: Vec<(Option<u32>, u32, TypeId)> = Vec::new();
        for projection in &place.projection {
            match projection {
                Projection::Downcast { variant: v } => variant = Some(*v),
                Projection::Field { field, ty } => {
                    steps.push((variant.take(), *field, *ty));
                }
                _ => return Err(decline(OpClass::Place, "field chain with a non-field step")),
            }
        }
        for (index, (variant, field, ty)) in steps.iter().enumerate() {
            if index + 1 == steps.len() {
                break;
            }
            let next = self.op(
                OpKind::Field {
                    base: cur,
                    variant: *variant,
                    field: *field,
                },
                *ty,
            );
            chain.push((cur, *variant, *field));
            cur = next;
        }
        let Some((variant, field, _)) = steps.last().copied() else {
            return Err(decline(OpClass::Place, "empty field chain"));
        };
        self.effect(OpKind::SetField {
            base: cur,
            variant,
            field,
            v: value,
        });
        // Write back up the chain.
        let mut written = cur;
        for (base, variant, field) in chain.into_iter().rev() {
            self.effect(OpKind::SetField {
                base,
                variant,
                field,
                v: written,
            });
            written = base;
        }
        Ok(())
    }

    // -- operands and rvalues -----------------------------------------------------------------

    fn constant(&mut self, constant: &Constant, ty: TypeId) -> ValueId {
        let tree = match constant {
            Constant::ZeroSized => ConstTree::Unit,
            Constant::Scalar { bits, bytes } => ConstTree::Scalar {
                bits: *bits,
                bytes: *bytes,
            },
            Constant::String(id) => ConstTree::Str(*id),
            Constant::Pointer { target, offset } => ConstTree::Global {
                target: *target,
                offset: *offset,
            },
            Constant::Memory(tree) => tree.clone(),
        };
        self.op(OpKind::Const(tree), ty)
    }

    fn operand(&mut self, operand: &Operand) -> Result<ValueId, Decline> {
        match &operand.kind {
            OperandKind::Constant(constant) => Ok(self.constant(constant, operand.ty)),
            OperandKind::RuntimeCheck(value) => Ok(self.op(
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(*value),
                    bytes: 1,
                }),
                operand.ty,
            )),
            OperandKind::Copy(place) => {
                let value = self.read_place(place)?;
                if self.table.needs_clone(operand.ty) {
                    Ok(self.op(OpKind::Copy(value), operand.ty))
                } else {
                    Ok(value)
                }
            }
            OperandKind::Move(place) => {
                let value = self.read_place(place)?;
                let preserved = if place.projection.is_empty() {
                    self.analysis
                        .identity_preserved_locals
                        .contains(&place.local)
                } else {
                    let (downcast, field) = single_field(&place.projection);
                    field.is_some_and(|field| {
                        self.analysis.identity_preserved_fields.contains(&(
                            place.local,
                            downcast,
                            field,
                        ))
                    })
                };
                if preserved && self.table.needs_clone(operand.ty) {
                    return Ok(self.op(OpKind::Copy(value), operand.ty));
                }
                let bare_value = place.projection.is_empty()
                    && matches!(self.kinds[place.local.0 as usize], LocalKind::Value);
                let movable = self.moves
                    && bare_value
                    && self.table.needs_clone(operand.ty)
                    && !self.analysis.uses[place.local.0 as usize].dropped;
                if movable {
                    Ok(self.op(OpKind::Move(value), operand.ty))
                } else {
                    Ok(value)
                }
            }
        }
    }

    fn rvalue(&mut self, rvalue: &Rvalue, result_ty: TypeId) -> Result<ValueId, Decline> {
        Ok(match rvalue {
            Rvalue::Use(operand) | Rvalue::WrapUnsafeBinder(operand) => self.operand(operand)?,
            Rvalue::CopyForDeref(place) => self.read_place(place)?,
            Rvalue::Repeat { value, count } => {
                let v = self.operand(value)?;
                self.op(OpKind::Repeat { v, count: *count }, result_ty)
            }
            Rvalue::Reference { kind, place } => {
                let mutable = matches!(
                    kind,
                    BorrowKind::Mutable | BorrowKind::TwoPhase | BorrowKind::ClosureCapture
                );
                let root = self.root_of(place.local);
                let path = self.full_path(place);
                self.op(
                    OpKind::BorrowView {
                        root,
                        path,
                        mutable,
                    },
                    result_ty,
                )
            }
            Rvalue::Reborrow { mutable, place } => {
                let root = self.root_of(place.local);
                let path = self.full_path(place);
                self.op(
                    OpKind::BorrowView {
                        root,
                        path,
                        mutable: *mutable,
                    },
                    result_ty,
                )
            }
            Rvalue::RawPointer { kind, place } => {
                let mutable = matches!(kind, crate::jir::semantic::RawPointerKind::Mutable);
                let root = self.root_of(place.local);
                let path = self.full_path(place);
                self.op(
                    OpKind::RawView {
                        root,
                        path,
                        mutable,
                    },
                    result_ty,
                )
            }
            Rvalue::Cast {
                kind,
                value,
                result,
            } => {
                let v = self.operand(value)?;
                self.op(
                    OpKind::Cast {
                        kind: *kind,
                        v,
                        from: value.ty,
                        to: *result,
                    },
                    result_ty,
                )
            }
            Rvalue::Binary { op, left, right } => {
                let l = self.operand(left)?;
                let r = self.operand(right)?;
                self.op(
                    OpKind::Binary {
                        op: *op,
                        l,
                        r,
                        ty: left.ty,
                    },
                    result_ty,
                )
            }
            Rvalue::Unary { op, value } => {
                let v = self.operand(value)?;
                self.op(
                    OpKind::Unary {
                        op: *op,
                        v,
                        ty: value.ty,
                    },
                    result_ty,
                )
            }
            Rvalue::Discriminant(place) => {
                let base = self.read_place(place)?;
                self.op(OpKind::Discriminant(base), result_ty)
            }
            Rvalue::Aggregate {
                kind,
                result,
                operands,
            } => {
                let mut fields = Vec::with_capacity(operands.len());
                for operand in operands {
                    fields.push(self.operand(operand)?);
                }
                match kind {
                    AggregateKind::RawPointer { pointee, .. } => {
                        return self.pointer_from_parts(*pointee, fields, *result);
                    }
                    AggregateKind::Adt {
                        variant,
                        active_field,
                        ..
                    } => self.op(
                        OpKind::Aggregate {
                            ty: *result,
                            variant: *variant,
                            active_field: *active_field,
                            fields,
                        },
                        result_ty,
                    ),
                    AggregateKind::Array(_)
                    | AggregateKind::Tuple
                    | AggregateKind::Closure(_)
                    | AggregateKind::Coroutine(_)
                    | AggregateKind::CoroutineClosure(_) => self.op(
                        OpKind::Aggregate {
                            ty: *result,
                            variant: 0,
                            active_field: None,
                            fields,
                        },
                        result_ty,
                    ),
                }
            }
        })
    }

    /// `AggregateKind::RawPointer`: a pointer built from its data half and its metadata.
    fn pointer_from_parts(
        &mut self,
        pointee: TypeId,
        fields: Vec<ValueId>,
        result: TypeId,
    ) -> Result<ValueId, Decline> {
        let [data, meta] = fields.as_slice() else {
            return Err(decline(
                OpClass::Rvalue,
                "raw pointer aggregate without exactly two operands",
            ));
        };
        let kind = self
            .table
            .get(self.table.peeled(pointee))
            .map(|descriptor| descriptor.kind.clone());
        match kind {
            Some(TypeKind::Slice(_) | TypeKind::Str | TypeKind::Dynamic { .. }) => Ok(self.op(
                OpKind::SliceView {
                    ptr: *data,
                    len: *meta,
                },
                result,
            )),
            _ if self.is_sized(pointee) => {
                let from = self.ty_of(*data);
                Ok(self.op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: *data,
                        from,
                        to: result,
                    },
                    result,
                ))
            }
            _ if self.table.unsized_tail(pointee).is_some() => Ok(self.op(
                OpKind::SliceView {
                    ptr: *data,
                    len: *meta,
                },
                result,
            )),
            _ => Err(decline(
                OpClass::Unsize,
                "raw pointer to an unsized type built from parts",
            )),
        }
    }

    // -- statements ---------------------------------------------------------------------------

    fn statement(&mut self, statement: &StatementKind) -> Result<(), Decline> {
        match statement {
            StatementKind::Assign { destination, value } => {
                let v = self.rvalue(value, destination.ty)?;
                self.write_place(destination, v)
            }
            StatementKind::SetDiscriminant { place, variant } => {
                self.set_discriminant(place, *variant)
            }
            StatementKind::StorageLive(_)
            | StatementKind::StorageDead(_)
            | StatementKind::Nop
            | StatementKind::Assume(_) => Ok(()),
            StatementKind::CopyNonOverlapping {
                source,
                destination,
                count,
            } => {
                let Some(name) = self.analysis.copy_nonoverlapping(self.interns) else {
                    return Err(decline(
                        OpClass::Statement,
                        "copy_nonoverlapping statement without an interned intrinsic name",
                    ));
                };
                let Some(pointee) = self.table.pointee(source.ty) else {
                    return Err(decline(
                        OpClass::Statement,
                        "copy_nonoverlapping of a non-pointer",
                    ));
                };
                let src = self.operand(source)?;
                let dst = self.operand(destination)?;
                let count = self.operand(count)?;
                self.effect(OpKind::Intrinsic {
                    name,
                    types: vec![pointee],
                    fallback: None,
                    args: vec![src, dst, count],
                    track_caller: CallerLocation::None,
                });
                Ok(())
            }
        }
    }

    fn set_discriminant(&mut self, place: &Place, variant: u32) -> Result<(), Decline> {
        let Some(repr) = self.table.enum_repr(place.ty) else {
            return Err(decline(
                OpClass::Statement,
                "SetDiscriminant of a place that is not an enum",
            ));
        };
        if let Some((none_variant, some_variant, _)) = repr.niche_variants() {
            if variant == some_variant {
                // Writing `((opt as Some).<some_field>) = payload` already wrote the whole place.
                return Ok(());
            }
            if variant == none_variant {
                let none_fields = self
                    .table
                    .variants(self.table.peeled(place.ty))
                    .get(none_variant as usize)
                    .map_or(0, |v| v.fields.len());
                let tag = self.op(
                    OpKind::Const(ConstTree::Variant {
                        variant: none_variant,
                        fields: vec![ConstTree::Unit; none_fields],
                    }),
                    place.ty,
                );
                return self.write_place(place, tag);
            }
        }
        let object_form = matches!(
            repr,
            EnumRepr::Tag { fieldless: false }
                | EnumRepr::IntTag { fieldless: false }
                | EnumRepr::State
        ) && self.table.is_indirect(place.ty);
        if !object_form {
            // A primitive enum is its tag: the whole place is written.
            let tag = self.op(
                OpKind::Const(ConstTree::Variant {
                    variant,
                    fields: Vec::new(),
                }),
                place.ty,
            );
            return self.write_place(place, tag);
        }
        if place.projection.is_empty() {
            match self.kinds[place.local.0 as usize] {
                LocalKind::Value => {
                    let base = self.read_local(place.local);
                    self.effect(OpKind::SetDiscriminant { base, variant });
                }
                LocalKind::Cell(cell) => {
                    let ty = self.local_ty(place.local);
                    // A variant with no fields has nothing in the storage to keep, so the write
                    // is the whole value. Loading the cell instead would read storage that may
                    // not hold a value yet: MIR can give a local its value by `SetDiscriminant`
                    // alone (`assembly.rs`), and a load of an uninitialized cell is undefined.
                    let peeled = self.table.peeled(ty);
                    let fieldless = self.table.enum_repr(peeled) != Some(EnumRepr::State)
                        && self
                            .table
                            .variants(peeled)
                            .get(variant as usize)
                            .is_some_and(|descriptor| descriptor.fields.is_empty());
                    if fieldless && self.table.peeled(ty) == self.table.peeled(place.ty) {
                        let whole = self.op(
                            OpKind::Aggregate {
                                ty: place.ty,
                                variant,
                                active_field: None,
                                fields: Vec::new(),
                            },
                            place.ty,
                        );
                        self.effect(OpKind::CellStore { cell, v: whole });
                        return Ok(());
                    }
                    // Load, set, store back: exact under value semantics; the store is `x = x`.
                    let base = self.op(OpKind::CellLoad(cell), ty);
                    self.effect(OpKind::SetDiscriminant { base, variant });
                    self.effect(OpKind::CellStore { cell, v: base });
                }
            }
            return Ok(());
        }
        // Through a projection: the store-back idiom on a view.
        let root = self.root_of(place.local);
        let path = self.full_path(place);
        let view_ty = self.view_ty(place.ty, true)?;
        let view = self.op(
            OpKind::BorrowView {
                root,
                path,
                mutable: true,
            },
            view_ty,
        );
        // Under the baseline carrier a `Deref` of a pointer to an object-form enum is the object
        // itself, so the discriminant write lands on the pointee and a store-back would store the
        // object over itself. (The JIR-R interpreter copies on `Deref` and misses the write; the
        // dual-interpreter harness skips this shape.)
        let base = self.op(OpKind::Deref(view), place.ty);
        self.effect(OpKind::SetDiscriminant { base, variant });
        Ok(())
    }

    // -- terminators --------------------------------------------------------------------------

    fn terminator(&mut self, terminator: &Terminator) -> Result<TermShape, Decline> {
        Ok(match terminator {
            Terminator::Goto(target) => TermShape::Goto(SsaBlockId::from_source(*target)),
            Terminator::FalseEdge { real, .. } | Terminator::FalseUnwind { real, .. } => {
                TermShape::Goto(SsaBlockId::from_source(*real))
            }
            Terminator::Switch { .. } if self.fold && folded_switch(terminator).is_some() => {
                TermShape::Goto(SsaBlockId::from_source(
                    folded_switch(terminator).expect("checked"),
                ))
            }
            Terminator::Switch {
                discriminant,
                targets,
                otherwise,
            } => {
                let scrut = self.operand(discriminant)?;
                TermShape::Switch {
                    scrut,
                    scrut_ty: discriminant.ty,
                    cases: targets
                        .iter()
                        .map(|(value, target)| (*value, SsaBlockId::from_source(*target)))
                        .collect(),
                    default: SsaBlockId::from_source(*otherwise),
                }
            }
            Terminator::Return => {
                let ret = LocalId(0);
                // A zero-sized result returns nothing, assigned or not (v1 returns nothing for
                // `()`; the interpreters agree on the type's one value).
                if self.table.is_zst(self.fn_body.signature.result) {
                    return Ok(TermShape::Return(None));
                }
                match self.kinds[0] {
                    LocalKind::Cell(cell) => {
                        let ty = self.local_ty(ret);
                        let value = self.op(OpKind::CellLoad(cell), ty);
                        TermShape::Return(Some(value))
                    }
                    LocalKind::Value => match self.read_variable(ret, self.block) {
                        Some(value) => TermShape::Return(Some(value)),
                        None => {
                            self.undefined.insert(ret);
                            TermShape::Return(None)
                        }
                    },
                }
            }
            Terminator::Unreachable => TermShape::Unreachable,
            Terminator::UnwindResume => TermShape::Throw,
            // An unwind leaving a function that cannot unwind: under `-Cpanic=unwind` rustc ends
            // the cleanup path of an `extern "C" fn` this way where a Rust one ends in
            // `UnwindResume`. A Rust panic is already an abort that every handler rethrows without
            // running cleanup (`__rt.is_abort`), so what reaches this block is a host exception,
            // and the contract is that it leaves the function with its identity once the drops
            // have run: the same rethrow of the caught exception as `UnwindResume`.
            Terminator::UnwindTerminate(TerminateReason::Abi) => TermShape::Throw,
            Terminator::UnwindTerminate(TerminateReason::InCleanup)
                if !self.normal_sources.is_empty() =>
            {
                return Err(decline(
                    OpClass::Terminator,
                    "exception termination requires a separate abort boundary",
                ));
            }
            Terminator::UnwindTerminate(TerminateReason::InCleanup) => TermShape::Throw,
            Terminator::Call(call) => self.call(call)?,
            Terminator::Drop {
                place,
                target,
                async_drop,
                glue,
                unwind,
                ..
            } => {
                if async_drop.is_some() {
                    return Err(decline(OpClass::Drop, "async drop"));
                }
                let src_block = self.current_source_block();
                if let Some(normal) = self.normal_blocks[src_block] {
                    let root = self.root_of(place.local);
                    let path = self.full_path(place);
                    let Unwind::Cleanup(unwind) = unwind else {
                        unreachable!()
                    };
                    TermShape::Invoke {
                        op: Box::new(InvokeOp::effect(
                            self.origin,
                            ThrowingOpKind::Drop {
                                root,
                                path,
                                glue: *glue,
                            },
                        )),
                        normal,
                        unwind: SsaBlockId::from_source(*unwind),
                    }
                } else {
                    if !matches!(glue, crate::jir::semantic::DropGlue::None) {
                        let root = self.root_of(place.local);
                        let path = self.full_path(place);
                        self.effect(OpKind::Drop {
                            root,
                            path,
                            glue: *glue,
                        });
                    }
                    TermShape::Goto(SsaBlockId::from_source(*target))
                }
            }
            Terminator::Assert {
                condition,
                expected,
                message,
                target,
                unwind,
                track_caller,
            } => {
                let cond = self.operand(condition)?;
                let msg = self.assert_message(message)?;
                let kind = ThrowingOpKind::Assert {
                    cond,
                    expected: *expected,
                    msg,
                    track_caller: *track_caller,
                };
                let src_block = self.current_source_block();
                match self.normal_blocks[src_block] {
                    Some(normal) => {
                        let Unwind::Cleanup(unwind) = unwind else {
                            unreachable!()
                        };
                        TermShape::Invoke {
                            op: Box::new(InvokeOp::effect(self.origin, kind)),
                            normal,
                            unwind: SsaBlockId::from_source(*unwind),
                        }
                    }
                    None => {
                        self.effect(kind.into());
                        TermShape::Goto(SsaBlockId::from_source(*target))
                    }
                }
            }
        })
    }

    fn assert_message(&mut self, message: &AssertMessage) -> Result<RAssertMessage, Decline> {
        Ok(match message {
            AssertMessage::BoundsCheck { length, index } => RAssertMessage::BoundsCheck {
                length: self.operand(length)?,
                index: self.operand(index)?,
            },
            AssertMessage::Overflow { op, left, right } => RAssertMessage::Overflow {
                op: *op,
                left: self.operand(left)?,
                right: self.operand(right)?,
            },
            AssertMessage::OverflowNeg(v) => RAssertMessage::OverflowNeg(self.operand(v)?),
            AssertMessage::DivisionByZero(v) => RAssertMessage::DivisionByZero(self.operand(v)?),
            AssertMessage::RemainderByZero(v) => RAssertMessage::RemainderByZero(self.operand(v)?),
            AssertMessage::ResumedAfterReturn(kind) => RAssertMessage::ResumedAfterReturn(*kind),
            AssertMessage::ResumedAfterPanic(kind) => RAssertMessage::ResumedAfterPanic(*kind),
            AssertMessage::ResumedAfterDrop(kind) => RAssertMessage::ResumedAfterDrop(*kind),
            AssertMessage::MisalignedPointer { required, found } => {
                RAssertMessage::MisalignedPointer {
                    required: self.operand(required)?,
                    found: self.operand(found)?,
                }
            }
            AssertMessage::NullPointer => RAssertMessage::NullPointer,
            AssertMessage::NullReference => RAssertMessage::NullReference,
            AssertMessage::InvalidEnum(v) => RAssertMessage::InvalidEnum(self.operand(v)?),
        })
    }

    fn call(&mut self, call: &Call) -> Result<TermShape, Decline> {
        let indirect_fn = match &call.callee {
            Callee::Indirect { function, .. } => Some(self.operand(function)?),
            _ => None,
        };
        let mut args = Vec::with_capacity(call.arguments.len());
        for argument in &call.arguments {
            args.push(self.operand(argument)?);
        }
        let dest_ty = call.destination.ty;
        let diverges = call.target.is_none();
        let zst = self.table.is_zst(dest_ty);
        let produces = !diverges && !zst && !matches!(call.callee, Callee::Nop);
        let src_block = self.current_source_block();
        let folded_false = matches!(
            &call.callee,
            Callee::Intrinsic { name, .. }
                if self.fold
                    && self.normal_blocks[src_block].is_none()
                    && matches!(
                        self.interns.str(*name),
                        Some("is_val_statically_known" | "contract_checks")
                    )
        );
        if folded_false {
            // Compile-time-false on this target: the printer already spells these intrinsics
            // `false` (`js/intrinsics.rs`), but only a `Const` lets `opt::dce` fold the
            // `if (false)` arm away. Folded under the same flag as the `RuntimeCheck` switches
            // ([`build_with`]), so the `off` lane's text is untouched.
            let kind = OpKind::Const(ConstTree::Scalar { bits: 0, bytes: 1 });
            if produces {
                let value = self.op(kind, dest_ty);
                self.write_place(&call.destination, value)?;
            } else {
                self.effect(kind);
                if !diverges && (!zst || call.destination.projection.is_empty()) {
                    let unit = self.op(OpKind::Const(ConstTree::Unit), dest_ty);
                    self.write_place(&call.destination, unit)?;
                }
            }
            if !diverges {
                if let Some(locals) = self.analysis.assembly.after_call.get(&src_block) {
                    self.fresh_storage(locals);
                }
            }
            return Ok(match call.target {
                Some(target) => TermShape::Goto(SsaBlockId::from_source(target)),
                None => TermShape::Unreachable,
            });
        }
        let kind = match &call.callee {
            Callee::Intrinsic {
                name,
                types,
                fallback,
            } => ThrowingOpKind::Intrinsic {
                name: *name,
                types: types.clone(),
                fallback: *fallback,
                args,
                track_caller: call.track_caller,
            },
            callee => {
                let rcallee = match callee {
                    Callee::Direct(target) => RCallee::Direct {
                        item: target.item,
                        link_name: target.link_name,
                    },
                    Callee::Foreign { definition, symbol } => RCallee::Foreign {
                        definition: *definition,
                        symbol: *symbol,
                    },
                    Callee::Indirect { signature, .. } => RCallee::Indirect {
                        function: indirect_fn.expect("indirect call computed function operand"),
                        signature: *signature,
                    },
                    Callee::Virtual { slot, receiver } => RCallee::Virtual {
                        slot: *slot,
                        receiver: *receiver,
                    },
                    Callee::Runtime { member, sysroot } => RCallee::Runtime {
                        member: *member,
                        sysroot: *sysroot,
                    },
                    Callee::Nop => RCallee::Nop,
                    Callee::Intrinsic { .. } => unreachable!("handled above"),
                };
                ThrowingOpKind::Call {
                    callee: rcallee,
                    args,
                    track_caller: call.track_caller,
                    semantic: call.semantic.clone(),
                }
            }
        };
        if let Some(normal) = self.normal_blocks[src_block] {
            let result = if produces {
                let value = self.fb.value(dest_ty, self.origin);
                self.call_results[src_block] = Some(value);
                Some(value)
            } else {
                None
            };
            let Unwind::Cleanup(unwind) = call.unwind else {
                unreachable!()
            };
            return Ok(TermShape::Invoke {
                op: Box::new(InvokeOp::new(result, self.origin, kind)),
                normal,
                unwind: SsaBlockId::from_source(unwind),
            });
        }
        if produces {
            let value = self.op(kind.into(), dest_ty);
            self.write_place(&call.destination, value)?;
        } else {
            self.effect(kind.into());
            if !diverges && (!zst || call.destination.projection.is_empty()) {
                // A `()`-returning call still defines its destination.
                let unit = self.op(OpKind::Const(ConstTree::Unit), dest_ty);
                self.write_place(&call.destination, unit)?;
            }
        }
        if !diverges {
            if let Some(locals) = self.analysis.assembly.after_call.get(&src_block) {
                self.fresh_storage(locals);
            }
        }
        Ok(match call.target {
            Some(target) => TermShape::Goto(SsaBlockId::from_source(target)),
            None => TermShape::Unreachable,
        })
    }

    // -- finishing ----------------------------------------------------------------------------

    /// Resolves parameter replacements, drops removed parameters, and installs the terminators
    /// with their edge arguments.
    fn finish(mut self) -> Result<(Func, BTreeMap<ValueId, LocalId>), Decline> {
        // Edge arguments: for each (pred, succ), the operands of succ's surviving params.
        let mut edge_args: BTreeMap<(SsaBlockId, SsaBlockId), Vec<ValueId>> = BTreeMap::new();
        for block in self.successors.indices() {
            if !self.reachable[block] {
                continue;
            }
            let params: Vec<ValueId> = self.fb.func().blocks[block.to_rblock()].params.clone();
            let kept: Vec<ValueId> = params
                .iter()
                .copied()
                .filter(|param| self.params.get(param).is_none_or(Param::is_live))
                .collect();
            for (index, pred) in self.preds[block].iter().enumerate() {
                let mut args = Vec::with_capacity(kept.len());
                for param in &kept {
                    let operand = self.params.get(param).and_then(|info| match &info.state {
                        ParamState::Live { operands } => operands.get(index).copied().flatten(),
                        ParamState::Replaced(_) => None,
                    });
                    match operand {
                        Some(operand) => args.push(self.resolve(operand)),
                        None => {
                            return Err(decline(
                                OpClass::Terminator,
                                "block parameter without an operand on an incoming edge",
                            ));
                        }
                    }
                }
                edge_args.insert((*pred, block), args);
            }
        }
        // Rewrite every value use through the parameter replacement state and drop removed params.
        let params_table = std::mem::take(&mut self.params);
        let resolve = |v: ValueId| -> ValueId {
            let mut value = v;
            let mut steps = 0;
            while let Some(next) = params_table.get(&value).and_then(Param::replacement) {
                value = next;
                steps += 1;
                if steps > params_table.len() {
                    break;
                }
            }
            value
        };
        let removed: BTreeSet<ValueId> = params_table
            .iter()
            .filter(|(_, info)| !info.is_live())
            .map(|(param, _)| *param)
            .collect();
        let mut terms = std::mem::take(&mut self.terms);
        let local_of_value = std::mem::take(&mut self.local_of_value);
        let local_origins: Vec<OriginId> = (0..self.locals.len())
            .map(|index| self.local_origin(LocalId(index as u32)))
            .collect();
        let mut func = self.fb.finish();
        // A value that defines a MIR local carries the local's origin, whose `local_name` is
        // what the value is named after.
        for (&value, &local) in &local_of_value {
            if let Some(def) = func.values.get_mut(value) {
                if let Some(origin) = local_origins.get(local.0 as usize) {
                    def.origin = *origin;
                }
            }
        }
        for block in &mut func.blocks {
            block.params.retain(|param| !removed.contains(param));
            for op in &mut block.plain_ops {
                op.kind.visit_values_mut(|v| *v = resolve(*v));
            }
        }
        for (block, slot) in terms.iter_enumerated_mut() {
            let Some(shape) = slot.take() else {
                continue;
            };
            let args = |target: SsaBlockId| -> Vec<ValueId> {
                edge_args.get(&(block, target)).cloned().unwrap_or_default()
            };
            let term = match shape {
                TermShape::Goto(target) => {
                    RTerm::Goto(BlockTarget::new(target.to_rblock(), args(target)))
                }
                TermShape::Invoke {
                    mut op,
                    normal,
                    unwind,
                } => {
                    op.visit_values_mut(|v| *v = resolve(*v));
                    RTerm::Invoke {
                        op,
                        normal: BlockTarget::new(normal.to_rblock(), args(normal)),
                        unwind: BlockTarget::new(unwind.to_rblock(), args(unwind)),
                    }
                }
                TermShape::Switch {
                    scrut,
                    scrut_ty,
                    cases,
                    default,
                } => RTerm::Switch {
                    scrut: resolve(scrut),
                    scrut_ty,
                    cases: cases
                        .into_iter()
                        .map(|(value, target)| {
                            SwitchCase::new(
                                value,
                                BlockTarget::new(target.to_rblock(), args(target)),
                            )
                        })
                        .collect(),
                    default: BlockTarget::new(default.to_rblock(), args(default)),
                },
                TermShape::Return(v) => RTerm::Return(v.map(resolve)),
                TermShape::Unreachable => RTerm::Unreachable,
                TermShape::Throw => RTerm::Throw(None),
            };
            func.blocks[block.to_rblock()].term = term;
        }
        // A removed parameter is referenced by nothing now and defined by nothing either, which
        // the verifier rejects: compact it out of the value table and remap `local_of_value` to
        // match the post-compaction ValueIds.
        let remap = compact_values_with_map(&mut func, &removed);
        let remapped_locals = if remap.is_empty() {
            local_of_value
        } else {
            local_of_value
                .into_iter()
                .filter_map(|(v, local)| {
                    remap
                        .get(v.0 as usize)
                        .copied()
                        .flatten()
                        .map(|nv| (nv, local))
                })
                .collect()
        };
        Ok((func, remapped_locals))
    }
}

/// Removes the values in `dead` (unreferenced by construction) from the function's value table,
/// renumbering every remaining reference.
///
/// `pub(crate)` because `opt/dce.rs` deletes definitions too, and a value with no definition site
/// is what `Func::verify` rejects with "value vN is never defined".
pub(crate) fn compact_values(func: &mut Func, dead: &BTreeSet<ValueId>) {
    let _ = compact_values_with_map(func, dead);
}

fn compact_values_with_map(func: &mut Func, dead: &BTreeSet<ValueId>) -> Vec<Option<ValueId>> {
    if dead.is_empty() {
        return Vec::new();
    }
    let mut map: Vec<Option<ValueId>> = Vec::with_capacity(func.values.len());
    let mut values = IndexVec::with_capacity(func.values.len());
    for (v, def) in func.values.iter_enumerated() {
        if dead.contains(&v) {
            map.push(None);
        } else {
            map.push(Some(values.push(*def)));
        }
    }
    let renumber = |v: ValueId| -> ValueId { map[v.0 as usize].unwrap_or(v) };
    func.values = values;
    for block in &mut func.blocks {
        block.params = block.params.iter().map(|v| renumber(*v)).collect();
        for mut op in block.all_ops_mut() {
            if let Some(result) = op.result_mut() {
                *result = renumber(*result);
            }
            op.visit_values_mut(|v| *v = renumber(*v));
        }
        block.term.visit_values_mut(|v| *v = renumber(*v));
    }
    map
}

/// The single field write `[Downcast?, Field]` of a projection, if that is its whole shape.
fn single_field(projection: &[Projection]) -> (Option<u32>, Option<u32>) {
    match projection {
        [Projection::Field { field, .. }] => (None, Some(*field)),
        [Projection::Downcast { variant }, Projection::Field { field, .. }] => {
            (Some(*variant), Some(*field))
        }
        _ => (None, None),
    }
}

/// The successors of a terminator along non-unwind edges.
/// The one target of a `Switch` on a `RuntimeCheck` constant (`ub_checks`), which is decided
/// at compile time: the case matching the constant, else `otherwise`. The other arm — the
/// `precondition_check` call — is dead code v1's per-item optimizer folded away before it
/// counted references, and it never enters the graph here.
fn folded_switch(terminator: &Terminator) -> Option<BlockId> {
    let Terminator::Switch {
        discriminant:
            Operand {
                kind: OperandKind::RuntimeCheck(value),
                ..
            },
        targets,
        otherwise,
    } = terminator
    else {
        return None;
    };
    let wanted = u128::from(*value);
    Some(
        targets
            .iter()
            .find(|(case, _)| *case == wanted)
            .map_or(*otherwise, |(_, target)| *target),
    )
}

/// Calls, observable drops, and non-elided assertions retain their cleanup edge so local `Drop`
/// destructors run when a catchable Rust panic unwinds under `-Cpanic=unwind`. Imaginary edges
/// do not execute, a no-glue drop cannot throw, and optional arithmetic overflow checks are
/// elided by the emitter.
fn cleanup_target(terminator: &Terminator) -> Option<BlockId> {
    match terminator {
        Terminator::Call(Call {
            unwind: Unwind::Cleanup(target),
            ..
        }) => Some(*target),
        Terminator::Drop {
            unwind: Unwind::Cleanup(target),
            glue,
            ..
        } if !matches!(glue, crate::jir::semantic::DropGlue::None) => Some(*target),
        Terminator::Assert {
            unwind: Unwind::Cleanup(target),
            ..
        } => Some(*target),
        _ => None,
    }
}

fn block_successors(terminator: &Terminator, fold: bool) -> Vec<BlockId> {
    if fold {
        if let Some(target) = folded_switch(terminator) {
            return vec![target];
        }
    }
    match terminator {
        Terminator::Goto(target) => vec![*target],
        Terminator::Switch {
            targets, otherwise, ..
        } => {
            let mut out: Vec<BlockId> = targets.iter().map(|(_, target)| *target).collect();
            out.push(*otherwise);
            out
        }
        Terminator::Call(call) => call.target.into_iter().collect(),
        Terminator::Drop { target, .. } | Terminator::Assert { target, .. } => vec![*target],
        Terminator::FalseEdge { real, .. } | Terminator::FalseUnwind { real, .. } => vec![*real],
        Terminator::Return
        | Terminator::Unreachable
        | Terminator::UnwindResume
        | Terminator::UnwindTerminate(_) => Vec::new(),
    }
}

/// Reachable block order, reachability flags, and deduplicated predecessor lists for SSA construction.
struct Cfg {
    order: Vec<SsaBlockId>,
    reachable: IndexVec<SsaBlockId, bool>,
    preds: IndexVec<SsaBlockId, Vec<SsaBlockId>>,
}

/// The reachable blocks in reverse postorder, the reachability flags, and the
/// predecessor lists (deduplicated, in discovery order) over those blocks.
fn cfg(successors: &IndexVec<SsaBlockId, Vec<SsaBlockId>>) -> Cfg {
    let n = successors.len();
    let mut reachable: IndexVec<SsaBlockId, bool> = IndexVec::from_elem(false, n);
    let mut postorder: Vec<SsaBlockId> = Vec::new();
    let mut stack: Vec<(SsaBlockId, usize)> = Vec::new();
    if n > 0 {
        reachable[SsaBlockId::ENTRY] = true;
        stack.push((SsaBlockId::ENTRY, 0));
    }
    while let Some((block, next)) = stack.last_mut() {
        let edges = &successors[*block];
        if *next < edges.len() {
            let successor = edges[*next];
            *next += 1;
            if successor.index() < n && !reachable[successor] {
                reachable[successor] = true;
                stack.push((successor, 0));
            }
        } else {
            postorder.push(*block);
            stack.pop();
        }
    }
    postorder.reverse();
    let mut preds: IndexVec<SsaBlockId, Vec<SsaBlockId>> = IndexVec::from_elem(Vec::new(), n);
    for &block in &postorder {
        for &successor in &successors[block] {
            if successor.index() < n && reachable[successor] && !preds[successor].contains(&block) {
                preds[successor].push(block);
            }
        }
    }
    Cfg {
        order: postorder,
        reachable,
        preds,
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::check;

#[cfg(test)]
mod ssa_demotion_tests {
    use super::*;
    use crate::jir::semantic::{
        AbiSignature, BasicBlock, BodySemantic, DefinitionId, ItemId, Local, Signature, Statement,
    };
    use crate::jir::types::{
        FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, TypeDescriptor,
    };

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "builds a two-local JIR-S body to verify selective UseAfterMove cell demotion"
    )]
    fn use_after_move_demotes_only_offending_local_and_keeps_move_checking_enabled() {
        const BOOL: TypeId = TypeId(1);
        const I32: TypeId = TypeId(2);
        const PAIR: TypeId = TypeId(3);

        let mut interns = Interns::new();
        let mk_js = |peeled, int, is_indirect, needs_clone, fields| JsFacts {
            int,
            is_indirect,
            needs_clone,
            crosses_transparent_union: false,
            transparent: None,
            peeled,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields,
        };
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: mk_js(BOOL, None, false, false, Vec::new()),
        });
        interns.intern_type(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: rcgjs_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: mk_js(
                I32,
                Some(IntFacts {
                    signed: true,
                    width: rcgjs_object::jir::types::IntWidth::W32,
                }),
                false,
                false,
                Vec::new(),
            ),
        });
        let pair_field = FieldDescriptor {
            key: FieldKey::Index(0),
            ty: I32,
            offset: 0,
        };
        interns.intern_type(TypeDescriptor {
            id: PAIR,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 3,
                },
                args: Vec::new(),
                kind: rcgjs_object::jir::types::AdtKind::Struct {
                    name: StrId(0),
                    fields: vec![pair_field.clone()],
                },
                meta: rcgjs_object::jir::types::AdtMeta::default(),
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: mk_js(PAIR, None, true, true, vec![pair_field]),
        });

        let locals = IndexVec::from(vec![
            Local {
                ty: PAIR,
                role: LocalRole::Return,
            },
            Local {
                ty: BOOL,
                role: LocalRole::Argument,
            },
            Local {
                ty: PAIR,
                role: LocalRole::Temporary,
            },
            Local {
                ty: PAIR,
                role: LocalRole::Temporary,
            },
            Local {
                ty: PAIR,
                role: LocalRole::Temporary,
            },
        ]);
        let c1 = Operand {
            ty: I32,
            kind: OperandKind::Constant(Constant::Scalar { bits: 1, bytes: 4 }),
        };
        let c2 = Operand {
            ty: I32,
            kind: OperandKind::Constant(Constant::Scalar { bits: 2, bytes: 4 }),
        };
        let mk_pair = |c: Operand| Rvalue::Aggregate {
            kind: AggregateKind::Adt {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 3,
                },
                variant: 0,
                active_field: None,
            },
            result: PAIR,
            operands: vec![c],
        };
        let place = |id: u32, ty: TypeId| Place {
            local: LocalId(id),
            projection: Vec::new(),
            ty,
        };

        let blocks = IndexVec::from(vec![
            // bb0: _2 = Pair(1); _4 = Pair(2); switch(_1) [0 -> bb2, otherwise -> bb1]
            BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: place(2, PAIR),
                            value: mk_pair(c1),
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: place(4, PAIR),
                            value: mk_pair(c2),
                        },
                    },
                ],
                terminator: Terminator::Switch {
                    discriminant: Operand {
                        ty: BOOL,
                        kind: OperandKind::Copy(place(1, BOOL)),
                    },
                    targets: vec![(0, BlockId(2))],
                    otherwise: BlockId(1),
                },
            },
            // bb1: _3 = move _2; goto bb3
            BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: place(3, PAIR),
                        value: Rvalue::Use(Operand {
                            ty: PAIR,
                            kind: OperandKind::Move(place(2, PAIR)),
                        }),
                    },
                }],
                terminator: Terminator::Goto(BlockId(3)),
            },
            // bb2: goto bb3
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Goto(BlockId(3)),
            },
            // bb3: _3 = copy _2 (UseAfterMove of _2!); _0 = move _4 (valid Move of _4!); return
            BasicBlock {
                cleanup: false,
                statements: vec![
                    Statement {
                        kind: StatementKind::Assign {
                            destination: place(3, PAIR),
                            value: Rvalue::Use(Operand {
                                ty: PAIR,
                                kind: OperandKind::Copy(place(2, PAIR)),
                            }),
                        },
                    },
                    Statement {
                        kind: StatementKind::Assign {
                            destination: place(0, PAIR),
                            value: Rvalue::Use(Operand {
                                ty: PAIR,
                                kind: OperandKind::Move(place(4, PAIR)),
                            }),
                        },
                    },
                ],
                terminator: Terminator::Return,
            },
        ]);
        let body = Body::Function(rcgjs_object::jir::semantic::FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 100,
                },
                instantiation: 0,
            },
            locals,
            blocks,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
                arguments: vec![BOOL],
                result: PAIR,
            },
        });

        let func = build_with(&body, None, &interns.types, &interns, false)
            .expect("targeted UseAfterMove demotion should succeed");
        func.verify_with_interns(&interns)
            .expect("resulting Func must pass full verification");
        assert!(
            !func.cells.is_empty(),
            "offending UseAfterMove local should be demoted to a cell"
        );
        let has_move = func
            .blocks
            .iter()
            .any(|b| b.all_ops().any(|op| matches!(op.kind, OpKind::Move(_))));
        assert!(
            has_move,
            "non-offending locals must retain OpKind::Move when UseAfterMove demotes only offending local"
        );
    }

    fn transparent_deref_fixture_interns() -> (
        rcgjs_object::jir::interns::Interns,
        TypeId,
        TypeId,
        TypeId,
        TypeId,
        TypeId,
    ) {
        use rcgjs_object::jir::semantic::DefinitionId;
        use rcgjs_object::jir::types::{
            AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
            PointerForm, TransparentField, TypeDescriptor, TypeKind,
        };
        use std::num::NonZeroU64;

        let mut interns = rcgjs_object::jir::interns::Interns::new();
        let (u64_ty, arr_ty, wrap_ty, ptr_wrap_ty, pair_ty, ptr_pair_ty, ref_u64_ty) = (
            TypeId(1),
            TypeId(2),
            TypeId(3),
            TypeId(4),
            TypeId(5),
            TypeId(6),
            TypeId(7),
        );
        let wrap_name = interns.intern_str("SharedSeed");
        let seeds_name = interns.intern_str("seeds");
        let pair_name = interns.intern_str("TwoFields");
        let tag_name = interns.intern_str("tag");
        let mk_js = |id: TypeId| JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            unsized_tail: None,
            peeled: id,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        };

        let mut u64_js = mk_js(u64_ty);
        u64_js.int = Some(IntFacts {
            signed: false,
            width: IntWidth::W64,
        });
        interns.types.insert(TypeDescriptor {
            id: u64_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: u64_js,
        });

        let mut arr_js = mk_js(arr_ty);
        arr_js.is_indirect = true;
        arr_js.needs_clone = true;
        interns.types.insert(TypeDescriptor {
            id: arr_ty,
            name: None,
            kind: TypeKind::Array {
                element: u64_ty,
                length: 4,
            },
            layout: LayoutFacts::sized(32, NonZeroU64::new(8).unwrap()),
            js: arr_js,
        });

        let mut wrap_js = mk_js(arr_ty);
        wrap_js.is_indirect = true;
        wrap_js.needs_clone = true;
        wrap_js.transparent = Some(TransparentField {
            field: 0,
            ty: arr_ty,
        });
        interns.types.insert(TypeDescriptor {
            id: wrap_ty,
            name: Some(wrap_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 201,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: wrap_name,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: arr_ty,
                        offset: 0,
                    }],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(32, NonZeroU64::new(8).unwrap()),
            js: wrap_js,
        });

        let mut pair_js = mk_js(pair_ty);
        pair_js.is_indirect = true;
        pair_js.needs_clone = true;
        interns.types.insert(TypeDescriptor {
            id: pair_ty,
            name: Some(pair_name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 202,
                },
                args: Vec::new(),
                kind: AdtKind::Struct {
                    name: pair_name,
                    fields: vec![
                        FieldDescriptor {
                            key: FieldKey::Name(seeds_name),
                            ty: arr_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(tag_name),
                            ty: u64_ty,
                            offset: 32,
                        },
                    ],
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(40, NonZeroU64::new(8).unwrap()),
            js: pair_js,
        });

        let mut insert_ptr = |id: TypeId, kind: TypeKind| {
            let mut js = mk_js(id);
            js.pointer_form = Some(PointerForm::Slot);
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind,
                layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
                js,
            });
        };
        insert_ptr(
            ptr_wrap_ty,
            TypeKind::RawPointer {
                pointee: wrap_ty,
                mutable: false,
            },
        );
        insert_ptr(
            ptr_pair_ty,
            TypeKind::RawPointer {
                pointee: pair_ty,
                mutable: false,
            },
        );
        insert_ptr(
            ref_u64_ty,
            TypeKind::Reference {
                pointee: u64_ty,
                mutable: false,
            },
        );
        (interns, u64_ty, arr_ty, wrap_ty, ptr_wrap_ty, ptr_pair_ty)
    }

    #[test]
    fn read_place_peels_transparent_field_between_deref_and_constant_index() {
        use rcgjs_object::index_vec::IndexVec;
        use rcgjs_object::jir::semantic::{
            AbiSignature, BasicBlock, Body, BodySemantic, DefinitionId, ItemId, Local, LocalId,
            Operand, OperandKind, Place, Projection, Rvalue, Signature, Statement, StatementKind,
            Terminator,
        };

        let (interns, u64_ty, arr_ty, wrap_ty, ptr_wrap_ty, ptr_pair_ty) =
            transparent_deref_fixture_interns();
        let pair_ty = TypeId(5);

        let build_case = |param_ty: TypeId, hash: u64| {
            let locals = IndexVec::from(vec![
                Local {
                    ty: u64_ty,
                    role: LocalRole::Return,
                },
                Local {
                    ty: param_ty,
                    role: LocalRole::Argument,
                },
            ]);
            let blocks = IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: vec![Statement {
                    kind: StatementKind::Assign {
                        destination: Place {
                            local: LocalId(0),
                            projection: Vec::new(),
                            ty: u64_ty,
                        },
                        value: Rvalue::Use(Operand {
                            ty: u64_ty,
                            kind: OperandKind::Copy(Place {
                                local: LocalId(1),
                                projection: vec![
                                    Projection::Deref,
                                    Projection::Field {
                                        field: 0,
                                        ty: arr_ty,
                                    },
                                    Projection::ConstantIndex {
                                        offset: 2,
                                        min_length: 4,
                                        from_end: false,
                                    },
                                ],
                                ty: u64_ty,
                            }),
                        }),
                    },
                }],
                terminator: Terminator::Return,
            }]);
            let body = Body::Function(rcgjs_object::jir::semantic::FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                locals,
                blocks,
                semantic: BodySemantic::Ordinary,
                signature: Signature {
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                    arguments: vec![param_ty],
                    result: u64_ty,
                },
            });
            build_with(&body, None, &interns.types, &interns, false).expect("build SSA")
        };

        // Transparent wrapper: [Deref, Field(0), ConstantIndex(2)] stays in one BorrowView without
        // emitting a whole-array OpKind::Deref of `wrap_ty`.
        let func_wrap = build_case(ptr_wrap_ty, 301);
        let ops_wrap: Vec<_> = func_wrap.blocks[RBlockId(0)].all_ops().collect();
        assert!(
            !ops_wrap.iter().any(|op| matches!(op.kind, OpKind::Deref(_))
                && op.result.is_some_and(|r| func_wrap.values[r].ty == wrap_ty)),
            "transparent wrapper must not emit whole-array Deref: {ops_wrap:?}"
        );
        assert!(
            ops_wrap.iter().any(|op| matches!(
                &op.kind,
                OpKind::BorrowView { path, .. }
                    if matches!(
                        path.as_slice(),
                        [Proj::Deref, Proj::Field { field: 0, .. }, Proj::ConstantIndex { offset: 2, .. }]
                    )
            )),
            "expected BorrowView([Deref, Field(0), ConstantIndex(2)]): {ops_wrap:?}"
        );

        // Non-transparent multi-field struct: keeps eager Deref of `pair_ty`.
        let func_pair = build_case(ptr_pair_ty, 302);
        let ops_pair: Vec<_> = func_pair.blocks[RBlockId(0)].all_ops().collect();
        assert!(
            ops_pair.iter().any(|op| matches!(op.kind, OpKind::Deref(_))
                && op.result.is_some_and(|r| func_pair.values[r].ty == pair_ty)),
            "non-transparent struct must keep eager Deref: {ops_pair:?}"
        );
    }
}
