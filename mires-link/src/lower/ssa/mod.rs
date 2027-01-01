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
//!   local itself (no projection, or only downcasts, opaque casts, and fields of transparent
//!   wrappers) and the type is not indirect. Such a cell is `boxed` (`[v]`), the one place a
//!   `{ buf, off }` slot can point at.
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

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeSet, HashMap};

use mires_object::index_vec::{Idx, IndexVec};

use crate::jir::decline::{Decline, LowerDecline, OpClass};
use crate::jir::interns::{Interns, StrId};
use crate::jir::origin::{CallerLocation, OriginId, OriginTable};
use crate::jir::repr::{
    BlockTarget, CallLikeThrowingOpKind, CellId, Func, FuncBuilder, InvokeOp, OpKind, PreAbi, Proj,
    RAssertMessage, RBlockId, RCallee, RTerm, Root, SwitchCase, ThrowingOpKind, ValueId,
    VerifiedFunc,
};
use crate::jir::semantic::{
    AggregateKind, AssertMessage, BasicBlock, BinaryOp, BlockId, BlockTable, Body, BorrowKind,
    Call, Callee, CastKind, ConstTree, Constant, FnBody, LocalId, LocalRole, LocalTable, Operand,
    OperandKind, Place, Projection, Rvalue, StatementKind, TerminateReason, Terminator, TypeId,
    UnaryOp, Unwind,
};
use crate::jir::types::{
    AdtKind, EnumRepr, FieldIdx, IntWidth, SpecializedEnumRepr, TypeKind, TypeTable, VariantIdx,
    WireEnumRepr,
};
use crate::jir::VerifyErrorKind;

use super::plan::{deferred_stmt_origin, deferred_term_origin, placeholder_view_ok, NO_ORIGIN};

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

const NONE_IDX: u32 = u32::MAX;

/// Builds the JIR-R function of `body`. When `fold_runtime_checks` is true (controlled by
/// `opts.applies(OptimizerPass::AstDce)`), a `SwitchInt` on a compile-time `RuntimeCheck`
/// constant (`ub_checks`) takes its decided edge and a basic block executing a compile-time-false
/// `Assume` (such as rustc's `UnreachablePropagation` lowering of `ub_checks()` inside
/// `hint::unreachable_unchecked` or `NonZero::new_unchecked`) folds to `RTerm::Unreachable`,
/// leaving dead `precondition_check` calls out of the graph.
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
    let mut cells: Vec<bool> = analysis.cells.clone();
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
            for local in builder.undefined {
                if let Some(slot) = cells.get_mut(local.0 as usize) {
                    *slot = true;
                }
            }
            continue;
        }
        let (mut func, local_of_value) = builder.finish()?;
        let unboxed_value_locals = ensure_addressable_cells(&mut func, table, &local_of_value);
        if !unboxed_value_locals.is_empty() {
            for local in unboxed_value_locals {
                let idx = local.0 as usize;
                if idx < cells.len() {
                    cells[idx] = true;
                    analysis.boxed[idx] = true;
                }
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
                    if let Some(slot) = cells.get_mut(local.0 as usize) {
                        if !*slot {
                            *slot = true;
                            demoted_any = true;
                        }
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
fn find_use_after_move_locals(func: &Func, local_of_value: &[u32]) -> BTreeSet<LocalId> {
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
            if let Some(&raw) = local_of_value.get(cur.0 as usize) {
                if raw != NONE_IDX {
                    locals.insert(LocalId(raw));
                    break;
                }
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
    local_of_value: &[u32],
) -> Vec<LocalId> {
    let mut needs_boxing: Vec<CellId> = Vec::new();
    let mut demote_locals: Vec<LocalId> = Vec::new();

    let stays_direct_root = |start_ty: TypeId, path: &[Proj]| -> bool {
        let mut ty = start_ty;
        let mut variant: Option<VariantIdx> = None;
        for proj in path {
            match proj {
                Proj::Downcast { variant: v } => variant = Some(VariantIdx(*v)),
                Proj::Field { field, ty: fty } => {
                    let transparent = table
                        .field(ty, variant, FieldIdx(*field))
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
                            needs_boxing.push(*cell);
                        }
                    }
                }
                Root::Value(v) => {
                    if let Some(ty) = func.ty(*v) {
                        if stays_direct_root(ty, path) {
                            if let Some(&raw) = local_of_value.get(v.0 as usize) {
                                if raw != NONE_IDX {
                                    demote_locals.push(LocalId(raw));
                                }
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

#[track_caller]
fn decline(op: OpClass, detail: impl Into<String>) -> Decline {
    Decline::Lower(LowerDecline::other(op, detail))
}

// -------------------------------------------------------------------------------------------
// The pre-pass: what the body does with each local
// -------------------------------------------------------------------------------------------

/// What one local is used for across a JIR-S body.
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

/// Adaptive `(pointee, mutable) -> Option<TypeId>` lookup over a crate-wide [`TypeTable`].
///
/// Avoids building a multi-thousand-entry `BTreeMap` per function when only 1-3 distinct synthetic
/// view types are queried: starts with direct early-exit scans cached in a tiny `Vec`, and
/// upgrades to a single hash map only when a function queries 4+ distinct pointee types.
enum RefLookup {
    Small {
        cache: Vec<((TypeId, bool), Option<TypeId>)>,
        misses: u8,
    },
    Full(HashMap<TypeId, [Option<TypeId>; 2]>),
}

impl Default for RefLookup {
    fn default() -> Self {
        Self::Small {
            cache: Vec::new(),
            misses: 0,
        }
    }
}

impl RefLookup {
    fn lookup(&mut self, table: &TypeTable, ty: TypeId, mutable: bool) -> Option<TypeId> {
        let mut_slot = usize::from(mutable);
        let alt_slot = 1 - mut_slot;
        match self {
            Self::Full(map) => {
                let pair = map.get(&ty).copied().unwrap_or([None, None]);
                pair[mut_slot].or(pair[alt_slot])
            }
            Self::Small { cache, misses } => {
                for &((cached_ty, cached_mut), res) in cache.iter() {
                    if cached_ty == ty && cached_mut == mutable {
                        return res;
                    }
                }
                if *misses < 3 {
                    *misses += 1;
                    let mut alt: Option<TypeId> = None;
                    for descriptor in table.iter() {
                        if let TypeKind::Reference {
                            pointee,
                            mutable: m,
                        } = descriptor.kind
                        {
                            if pointee == ty {
                                if m == mutable {
                                    cache.push(((ty, mutable), Some(descriptor.id)));
                                    return Some(descriptor.id);
                                }
                                if alt.is_none() {
                                    alt = Some(descriptor.id);
                                }
                            }
                        }
                    }
                    cache.push(((ty, mutable), alt));
                    cache.push(((ty, !mutable), alt));
                    return alt;
                }
                self.upgrade_to_full(table);
                self.lookup(table, ty, mutable)
            }
        }
    }

    fn upgrade_to_full(&mut self, table: &TypeTable) {
        let mut map: HashMap<TypeId, [Option<TypeId>; 2]> = HashMap::new();
        for descriptor in table.iter() {
            if let TypeKind::Reference { pointee, mutable } = descriptor.kind {
                let pair = map.entry(pointee).or_insert([None, None]);
                let slot = &mut pair[usize::from(mutable)];
                if slot.is_none() {
                    *slot = Some(descriptor.id);
                }
            }
        }
        *self = Self::Full(map);
    }
}

/// The pre-pass results shared by every construction pass.
struct Analysis {
    uses: Vec<LocalUse>,
    /// Dense flags for locals that are cells before any demotion, with whether each is boxed.
    cells: Vec<bool>,
    boxed: Vec<bool>,
    /// Indirect `(local, variant, field)` places that are both borrowed (or have a sub-place
    /// borrowed, or their enclosing local borrowed) and overwritten as a single field: must
    /// overwrite in place instead of rebinding the JS property so synthetic addresses stay stable.
    identity_preserved_fields: BTreeSet<(LocalId, Option<u32>, u32)>,
    /// Dense flags for indirect bare locals that are borrowed and can be overwritten without an
    /// intervening `StorageLive`: subsequent writes overwrite in place so synthetic addresses stay
    /// stable, and every `Move` out of the local is cloned via `OpKind::Copy`.
    identity_preserved_locals: Vec<bool>,
    has_identity_preserved_locals: bool,
    /// Indirect locals whose whole storage has a mutable or raw borrow taken: partial moves out
    /// of their fields must clone to detach from any later in-place overwrite through that borrow.
    mut_or_raw_borrowed_indirect_locals: Vec<bool>,
    has_mut_or_raw_borrowed_indirect_locals: bool,
    /// Where the locals assembled field by field need a fresh container.
    assembly: super::assembly::Assembly,
    /// Adaptive `(pointee, mutable) -> reference TypeId` lookup for synthetic views.
    references: RefCell<RefLookup>,
    /// Cached stand-in non-pointer type for pointer-typed synthetic views without a ref type.
    stand_in_view_ty: OnceCell<Option<TypeId>>,
    /// The `caller_location` parameter type, when the body takes one and the table has it.
    location_ty: Option<TypeId>,
    /// The id of `"copy_nonoverlapping"` in the interns, if interned (looked up on first use).
    copy_nonoverlapping: OnceCell<Option<StrId>>,
}

/// Whether an indirect non-ZST local type can participate in in-place identity preservation.
fn is_identity_eligible_indirect_ty(table: &TypeTable, ty: TypeId) -> bool {
    !table.is_zst(ty)
        && (crate::lower::js::byte_layout_union::byte_layout_union_size_table(table, ty).is_some()
            || matches!(
                table.get(table.peeled(ty)).map(|d| &d.kind),
                Some(
                    TypeKind::Adt {
                        kind: AdtKind::Struct { .. },
                        ..
                    } | TypeKind::Tuple(_)
                        | TypeKind::Array { .. }
                )
            ))
}

/// Returns `true` if `local` can be whole-written twice along some CFG path without an intervening
/// `StorageLive(local)` (e.g. `let mut slot;` declared outside a loop and assigned inside it).
/// Loop-scoped bindings (`for ... { let x = ...; }`) execute `StorageLive(x)` on every cycle
/// before writing `x`, so each iteration starts fresh storage and does not need to force a `Cell`.
fn written_twice_without_storage_live(
    blocks: &BlockTable,
    succs: &[Vec<usize>],
    local: LocalId,
    is_arg: bool,
) -> bool {
    let n = blocks.len();
    let mut kills_before_write = vec![false; n];
    let mut has_write_before_kill = vec![false; n];
    let mut ends_with_write = vec![false; n];
    for (bb_idx, block) in blocks.iter().enumerate() {
        let mut saw_write = false;
        let mut saw_kill = false;
        let mut live_write = false;
        for stmt in &block.statements {
            match &stmt.kind {
                StatementKind::StorageLive(l) if *l == local => {
                    if !saw_write {
                        saw_kill = true;
                    }
                    live_write = false;
                }
                StatementKind::Assign { destination, .. }
                    if destination.local == local && destination.projection.is_empty() =>
                {
                    if live_write {
                        return true;
                    }
                    if !saw_kill {
                        saw_write = true;
                    }
                    live_write = true;
                }
                StatementKind::SetDiscriminant { place, .. }
                    if place.local == local && place.projection.is_empty() =>
                {
                    if live_write {
                        return true;
                    }
                    if !saw_kill {
                        saw_write = true;
                    }
                    live_write = true;
                }
                _ => {}
            }
        }
        if let Terminator::Call(call) = &block.terminator {
            if call.destination.local == local && call.destination.projection.is_empty() {
                if live_write {
                    return true;
                }
                if !saw_kill {
                    saw_write = true;
                }
                live_write = true;
            }
        }
        kills_before_write[bb_idx] = saw_kill;
        has_write_before_kill[bb_idx] = saw_write;
        ends_with_write[bb_idx] = live_write;
    }

    let mut visited = vec![false; n];
    let mut work = Vec::new();
    if is_arg && n > 0 {
        visited[0] = true;
        work.push(0usize);
    }
    for (bb_idx, &wrote) in ends_with_write.iter().enumerate() {
        if wrote {
            for &s in &succs[bb_idx] {
                if !visited[s] {
                    visited[s] = true;
                    work.push(s);
                }
            }
        }
    }
    while let Some(bb) = work.pop() {
        if has_write_before_kill[bb] {
            return true;
        }
        if kills_before_write[bb] {
            continue;
        }
        for &s in &succs[bb] {
            if !visited[s] {
                visited[s] = true;
                work.push(s);
            }
        }
    }
    false
}

struct LoopIdentityLocals {
    identity_preserved: Vec<bool>,
    force_cell: Vec<bool>,
    any: bool,
}

/// Identifies explicitly reference/pointer-borrowed indirect locals whole-written inside a loop
/// that can be overwritten across iterations without an intervening `StorageLive`, marking them
/// `identity_preserved` + `force_cell` so moves clone and JS lowering overwrites in place.
fn collect_loop_identity_locals(
    blocks: &BlockTable,
    locals: &LocalTable,
    table: &TypeTable,
    ref_borrowed_indirect_locals: &[bool],
) -> LoopIdentityLocals {
    let n_locals = locals.len();
    let mut identity_preserved = vec![false; n_locals];
    let mut force_cell = vec![false; n_locals];
    let succs: Vec<Vec<usize>> = (0..blocks.len())
        .map(|i| {
            let term = &blocks[BlockId(i as u32)].terminator;
            let mut s: Vec<usize> = block_successors(term, BlockConstFold::None)
                .into_iter()
                .map(SsaBlockId::index)
                .collect();
            if let Some(unwind) = cleanup_target(term) {
                s.push(unwind.0 as usize);
            }
            s
        })
        .collect();
    let in_loop = crate::analysis::graph::cyclic_nodes(blocks.len(), |i| succs[i].clone());
    let mut def_in_loop = vec![false; n_locals];
    for (bb_idx, block) in blocks.iter().enumerate() {
        if !in_loop[bb_idx] {
            continue;
        }
        for statement in &block.statements {
            match &statement.kind {
                StatementKind::Assign { destination, .. } if destination.projection.is_empty() => {
                    if let Some(slot) = def_in_loop.get_mut(destination.local.0 as usize) {
                        *slot = true;
                    }
                }
                StatementKind::SetDiscriminant { place, .. } if place.projection.is_empty() => {
                    if let Some(slot) = def_in_loop.get_mut(place.local.0 as usize) {
                        *slot = true;
                    }
                }
                _ => {}
            }
        }
        if let Terminator::Call(call) = &block.terminator {
            if call.destination.projection.is_empty() {
                if let Some(slot) = def_in_loop.get_mut(call.destination.local.0 as usize) {
                    *slot = true;
                }
            }
        }
    }
    let mut any = false;
    for (local_id, decl) in locals.iter_enumerated() {
        let idx = local_id.0 as usize;
        if !(ref_borrowed_indirect_locals[idx]
            && def_in_loop[idx]
            && is_identity_eligible_indirect_ty(table, decl.ty))
        {
            continue;
        }
        if written_twice_without_storage_live(
            blocks,
            &succs,
            local_id,
            decl.role == LocalRole::Argument,
        ) {
            identity_preserved[idx] = true;
            force_cell[idx] = true;
            any = true;
        }
    }
    LoopIdentityLocals {
        identity_preserved,
        force_cell,
        any,
    }
}

/// First non-`Deref` field projection `(downcast, field, field_ty)` on `place`, if any.
fn leading_field(place: &Place) -> Option<(Option<u32>, u32, TypeId)> {
    let mut downcast = None;
    for projection in &place.projection {
        match projection {
            Projection::Downcast { variant } => downcast = Some(variant.as_u32()),
            Projection::OpaqueCast(_) | Projection::UnwrapUnsafeBinder(_) => {}
            Projection::Field { field, ty } => return Some((downcast, field.as_u32(), *ty)),
            _ => return None,
        }
    }
    None
}

#[derive(Clone, Copy)]
enum PlaceBorrow {
    None,
    ExplicitSharedRef,
    ExplicitMutOrRaw,
    DropOrProjection,
}

fn rvalue_explicit_borrow(value: &Rvalue) -> Option<(&Place, PlaceBorrow)> {
    match value {
        Rvalue::Reference { kind, place } => Some((
            place,
            match kind {
                BorrowKind::Shared | BorrowKind::FakeShallow | BorrowKind::FakeDeep => {
                    PlaceBorrow::ExplicitSharedRef
                }
                BorrowKind::Mutable | BorrowKind::TwoPhase | BorrowKind::ClosureCapture => {
                    PlaceBorrow::ExplicitMutOrRaw
                }
            },
        )),
        Rvalue::RawPointer { place, .. } => Some((place, PlaceBorrow::ExplicitMutOrRaw)),
        Rvalue::Reborrow { mutable, place } => Some((
            place,
            if *mutable {
                PlaceBorrow::ExplicitMutOrRaw
            } else {
                PlaceBorrow::ExplicitSharedRef
            },
        )),
        _ => None,
    }
}

impl Analysis {
    fn of(body: &Body, fn_body: &FnBody, table: &TypeTable, interns: &Interns) -> Analysis {
        let locals = &fn_body.locals;
        let blocks = &fn_body.blocks;
        let n_locals = locals.len();

        let mut uses = vec![LocalUse::default(); n_locals];
        let mut borrowed_indirect_locals = vec![false; n_locals];
        let mut any_borrowed_indirect_local = false;
        let mut ref_borrowed_indirect_locals = vec![false; n_locals];
        let mut any_ref_borrowed_indirect_local = false;
        let mut mut_or_raw_borrowed_indirect_locals = vec![false; n_locals];
        let mut has_mut_or_raw_borrowed_indirect_locals = false;
        let mut borrowed_indirect_fields: BTreeSet<(LocalId, Option<u32>, u32)> = BTreeSet::new();
        let mut written_single_indirect_fields: BTreeSet<(LocalId, Option<u32>, u32)> =
            BTreeSet::new();
        let mut has_assembly_cand = false;
        let mut has_set_discriminant = false;
        let mut record_place =
            |uses: &mut Vec<LocalUse>, place: &Place, borrow: PlaceBorrow, write: bool| {
                let local_idx = place.local.0 as usize;
                let Some(slot) = uses.get_mut(local_idx) else {
                    return;
                };
                if write {
                    if place.projection.is_empty() {
                        slot.defs += 1;
                    } else if !matches!(place.projection.first(), Some(Projection::Deref)) {
                        slot.proj_defs += 1;
                        has_assembly_cand = true;
                        let (downcast, field) = single_field(&place.projection);
                        if let Some(field) = field {
                            if table.is_indirect(place.ty)
                            || crate::lower::js::byte_layout_union::byte_layout_union_size_table(
                                table, place.ty,
                            )
                            .is_some()
                        {
                            written_single_indirect_fields.insert((place.local, downcast, field));
                        }
                        }
                    }
                }
                if !matches!(borrow, PlaceBorrow::None) {
                    let is_byte_layout_union_sub_borrow =
                        !matches!(place.projection.first(), Some(Projection::Deref))
                            && locals.get(place.local).is_some_and(|local| {
                                crate::lower::js::byte_layout_union::byte_layout_union_size_table(
                                    table, local.ty,
                                )
                                .is_some()
                            });
                    if names_the_local(place, locals, table) || is_byte_layout_union_sub_borrow {
                        slot.bare_borrowed = true;
                        if let Some(local) = locals.get(place.local) {
                            if table.is_indirect(local.ty)
                            || crate::lower::js::byte_layout_union::byte_layout_union_size_table(
                                table, local.ty,
                            )
                            .is_some()
                        {
                            borrowed_indirect_locals[local_idx] = true;
                            any_borrowed_indirect_local = true;
                            if matches!(
                                borrow,
                                PlaceBorrow::ExplicitSharedRef | PlaceBorrow::ExplicitMutOrRaw
                            ) {
                                ref_borrowed_indirect_locals[local_idx] = true;
                                any_ref_borrowed_indirect_local = true;
                            }
                            if matches!(borrow, PlaceBorrow::ExplicitMutOrRaw) {
                                mut_or_raw_borrowed_indirect_locals[local_idx] = true;
                                has_mut_or_raw_borrowed_indirect_locals = true;
                            }
                        }
                        }
                    }
                    if let Some((downcast, field, field_ty)) = leading_field(place) {
                        if table.is_indirect(field_ty)
                            || crate::lower::js::byte_layout_union::byte_layout_union_size_table(
                                table, field_ty,
                            )
                            .is_some()
                        {
                            borrowed_indirect_fields.insert((place.local, downcast, field));
                        }
                    }
                }
            };
        for block in blocks {
            for statement in &block.statements {
                match &statement.kind {
                    StatementKind::Assign { destination, value } => {
                        record_place(&mut uses, destination, PlaceBorrow::None, true);
                        if let Some((place, borrow)) = rvalue_explicit_borrow(value) {
                            record_place(&mut uses, place, borrow, false);
                        }
                    }
                    StatementKind::SetDiscriminant { place, .. } => {
                        if !matches!(place.projection.first(), Some(Projection::Deref)) {
                            has_set_discriminant = true;
                        }
                        let borrow = if !place.projection.is_empty() {
                            PlaceBorrow::DropOrProjection
                        } else {
                            PlaceBorrow::None
                        };
                        record_place(&mut uses, place, borrow, true);
                    }
                    _ => {}
                }
            }
            match &block.terminator {
                Terminator::Call(call) => {
                    record_place(&mut uses, &call.destination, PlaceBorrow::None, true);
                }
                Terminator::Drop { place, glue, .. } => {
                    if place.projection.is_empty() {
                        if let Some(slot) = uses.get_mut(place.local.0 as usize) {
                            slot.dropped = true;
                        }
                    }
                    if !matches!(glue, crate::jir::semantic::DropGlue::None) {
                        record_place(&mut uses, place, PlaceBorrow::DropOrProjection, false);
                    }
                }
                _ => {}
            }
        }
        let identity_preserved_fields: BTreeSet<(LocalId, Option<u32>, u32)> =
            if written_single_indirect_fields.is_empty() {
                BTreeSet::new()
            } else {
                written_single_indirect_fields
                    .into_iter()
                    .filter(|key| {
                        borrowed_indirect_fields.contains(key)
                            || borrowed_indirect_locals
                                .get(key.0 .0 as usize)
                                .copied()
                                .unwrap_or(false)
                    })
                    .collect()
            };
        let LoopIdentityLocals {
            identity_preserved: mut identity_preserved_locals,
            force_cell: force_loop_identity_cell,
            any: mut has_identity_preserved_locals,
        } = if any_ref_borrowed_indirect_local {
            collect_loop_identity_locals(blocks, locals, table, &ref_borrowed_indirect_locals)
        } else {
            LoopIdentityLocals {
                identity_preserved: vec![false; n_locals],
                force_cell: vec![false; n_locals],
                any: false,
            }
        };
        if any_borrowed_indirect_local {
            for (local_id, decl) in locals.iter_enumerated() {
                let idx = local_id.0 as usize;
                if !borrowed_indirect_locals[idx] || identity_preserved_locals[idx] {
                    continue;
                }
                let write_count = uses[idx].defs
                    + u32::from(decl.role == LocalRole::Argument)
                    + u32::from(uses[idx].proj_defs > 0);
                if uses[idx].defs > 0
                    && write_count > 1
                    && is_identity_eligible_indirect_ty(table, decl.ty)
                {
                    identity_preserved_locals[idx] = true;
                    has_identity_preserved_locals = true;
                }
            }
        }
        let mut cells = vec![false; n_locals];
        let mut boxed = vec![false; n_locals];
        // A local assembled in place needs its container made at points SSA values cannot
        // express (`assembly.rs`), so it is storage: a cell, allocated again at each point.
        let assembly = if has_assembly_cand || has_set_discriminant {
            let asm = super::assembly::Assembly::of(body, table);
            for local in asm.locals() {
                if let Some(slot) = cells.get_mut(local.0 as usize) {
                    *slot = true;
                }
            }
            asm
        } else {
            super::assembly::Assembly::default()
        };
        for (local_id, local) in locals.iter_enumerated() {
            let idx = local_id.0 as usize;
            let use_ = uses[idx];
            let is_arg = local.role == LocalRole::Argument;
            if use_.bare_borrowed && !table.is_indirect(local.ty) {
                cells[idx] = true;
                boxed[idx] = true;
            } else if force_loop_identity_cell[idx]
                || (use_.proj_defs > 0 && use_.defs == 0 && !is_arg)
            {
                cells[idx] = true;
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
            has_identity_preserved_locals,
            mut_or_raw_borrowed_indirect_locals,
            has_mut_or_raw_borrowed_indirect_locals,
            assembly,
            references: RefCell::new(RefLookup::default()),
            stand_in_view_ty: OnceCell::new(),
            location_ty,
            copy_nonoverlapping: OnceCell::new(),
        }
    }

    fn lookup_reference(&self, table: &TypeTable, ty: TypeId, mutable: bool) -> Option<TypeId> {
        self.references.borrow_mut().lookup(table, ty, mutable)
    }

    fn copy_nonoverlapping(&self, interns: &Interns) -> Option<StrId> {
        *self
            .copy_nonoverlapping
            .get_or_init(|| interns.str_id("copy_nonoverlapping"))
    }
}

/// Whether a place still names its local: every projection on it produces no JavaScript at all.
fn names_the_local(place: &Place, locals: &LocalTable, table: &TypeTable) -> bool {
    let Some(local) = locals.get(place.local) else {
        return false;
    };
    let mut ty = local.ty;
    let mut variant: Option<VariantIdx> = None;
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
                    .is_some_and(|f| f.key == mires_object::jir::types::FieldKey::Transparent);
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
    let loc_str = interns.str_id("Location")?;
    let is_location = |ty: TypeId| {
        let descriptor = table.get(ty)?;
        let TypeKind::Adt {
            kind: AdtKind::Struct { name, fields, .. },
            ..
        } = &descriptor.kind
        else {
            return None;
        };
        if fields.len() != 3 || *name != loc_str {
            return None;
        }
        let file = table.get(fields[FieldIdx(0)].ty)?;
        let TypeKind::Reference { pointee, .. } = file.kind else {
            return None;
        };
        if !matches!(table.get(pointee)?.kind, TypeKind::Str) {
            return None;
        }
        for field in &fields.as_slice()[1..] {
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

/// Compact per-local map `SsaBlockId -> ValueId` avoiding `O(locals * blocks)` upfront
/// allocation. Most MIR locals are temporaries written and read in a single block (`Single`) or a
/// handful of blocks (`Small`), promoting to a dense 4-byte-per-block table only for locals
/// active across many blocks.
#[derive(Clone)]
enum LocalDefs {
    Empty,
    Single(SsaBlockId, ValueId),
    Small(Vec<(SsaBlockId, ValueId)>),
    Dense(Vec<u32>),
}

impl LocalDefs {
    #[inline]
    fn get(&self, block: SsaBlockId) -> Option<ValueId> {
        match self {
            Self::Empty => None,
            Self::Single(b, v) => (*b == block).then_some(*v),
            Self::Small(entries) => {
                for &(b, v) in entries {
                    if b == block {
                        return Some(v);
                    }
                }
                None
            }
            Self::Dense(slots) => {
                let raw = slots[block.index()];
                (raw != NONE_IDX).then_some(ValueId(raw))
            }
        }
    }

    #[inline]
    fn set(&mut self, block: SsaBlockId, value: ValueId, num_blocks: usize) {
        match self {
            Self::Empty => *self = Self::Single(block, value),
            Self::Single(b0, v0) => {
                if *b0 == block {
                    *v0 = value;
                } else if num_blocks <= 16 && v0.0 != NONE_IDX && value.0 != NONE_IDX {
                    let mut slots = vec![NONE_IDX; num_blocks];
                    slots[b0.index()] = v0.0;
                    slots[block.index()] = value.0;
                    *self = Self::Dense(slots);
                } else {
                    *self = Self::Small(vec![(*b0, *v0), (block, value)]);
                }
            }
            Self::Small(entries) => {
                for (b, v) in entries.iter_mut() {
                    if *b == block {
                        *v = value;
                        return;
                    }
                }
                if entries.len() < 12 && entries.len() * 4 < num_blocks {
                    entries.push((block, value));
                } else if value.0 != NONE_IDX && entries.iter().all(|(_, v)| v.0 != NONE_IDX) {
                    let mut slots = vec![NONE_IDX; num_blocks];
                    for &(b, v) in entries.iter() {
                        slots[b.index()] = v.0;
                    }
                    slots[block.index()] = value.0;
                    *self = Self::Dense(slots);
                } else {
                    entries.push((block, value));
                }
            }
            Self::Dense(slots) => {
                if value.0 != NONE_IDX {
                    slots[block.index()] = value.0;
                } else {
                    let mut entries: Vec<(SsaBlockId, ValueId)> = slots
                        .iter()
                        .enumerate()
                        .filter(|&(_, &raw)| raw != NONE_IDX)
                        .map(|(i, &raw)| (SsaBlockId::new(i), ValueId(raw)))
                        .collect();
                    entries.push((block, value));
                    *self = Self::Small(entries);
                }
            }
        }
    }
}

/// A block parameter under construction (Braun's phi).
#[derive(Clone, Debug)]
struct Param {
    value: ValueId,
    block: SsaBlockId,
    local: LocalId,
    state: ParamState,
    /// Indices into `Builder::params` of parameters reading this parameter as an operand.
    users: Vec<u32>,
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
    /// Whether `RuntimeCheck` switches and false `Assume` blocks fold at build time (see
    /// [`build_with`]).
    fold: bool,
    /// Per-source-block compile-time folding decision (`Unreachable` or decided `Switch` target).
    block_folds: IndexVec<BlockId, BlockConstFold>,
    /// The locals whose read found no definition: demoted to cells for the next pass.
    undefined: Vec<LocalId>,
    undefined_seen: Vec<bool>,
    /// `current_def[local]` mapping `SsaBlockId -> ValueId`.
    current_def: Vec<LocalDefs>,
    num_blocks: usize,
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
    /// Dense table of block parameters under construction, indexed by `param_idx[value.0]`.
    params: Vec<Param>,
    param_idx: Vec<u32>,
    has_removed_params: bool,
    /// The terminator shape of each filled block.
    terms: IndexVec<SsaBlockId, Option<TermShape>>,
    /// The block being filled and the origin of the statement being lowered.
    block: SsaBlockId,
    origin: OriginId,
    /// Positional statement origin: the index of the first statement of each source block.
    statement_base: IndexVec<BlockId, usize>,
    /// Dense `ValueId -> LocalId` (`NONE_IDX` = none) for whole-local definitions.
    local_of_value: Vec<u32>,
    /// Precomputed per-local flag: whether `origins` assigns a user `local_name` to this local.
    local_has_user_name: Vec<bool>,
    /// Dense `ValueId -> bool` for `ConstTree::Unit` values (populated only when
    /// `analysis.has_identity_preserved_locals`).
    uninit_values: Vec<bool>,
}

impl<'a> Builder<'a> {
    fn new(
        fn_body: &'a FnBody,
        origins: Option<&'a OriginTable>,
        table: &'a TypeTable,
        interns: &'a Interns,
        analysis: &'a Analysis,
        cells: &[bool],
        flags: BuildFlags,
    ) -> Self {
        let BuildFlags {
            moves,
            fold_runtime_checks: fold,
        } = flags;
        let locals = &fn_body.locals;
        let blocks = &fn_body.blocks;
        let block_folds: IndexVec<BlockId, BlockConstFold> = if fold {
            blocks.iter().map(fold_block_runtime_checks).collect()
        } else {
            IndexVec::from_elem(BlockConstFold::None, blocks.len())
        };
        let mut successors: IndexVec<SsaBlockId, Vec<SsaBlockId>> = blocks
            .iter_enumerated()
            .map(|(src_id, block)| block_successors(&block.terminator, block_folds[src_id]))
            .collect();
        let mut normal_blocks: IndexVec<BlockId, Option<SsaBlockId>> =
            IndexVec::from_elem(None, blocks.len());
        let mut normal_sources: Vec<BlockId> = Vec::new();
        for (src_id, block) in blocks.iter_enumerated() {
            if block_folds[src_id] == BlockConstFold::Unreachable {
                continue;
            }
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
            let idx = local_id.0 as usize;
            if cells.get(idx).copied().unwrap_or(false) {
                let origin = origins
                    .and_then(|origins| origins.locals.get(local_id).copied())
                    .unwrap_or(NO_ORIGIN);
                let boxed = analysis.boxed.get(idx).copied().unwrap_or(false);
                let preserve_identity = (!boxed
                    || crate::lower::js::byte_layout_union::byte_layout_union_size_table(
                        table, local.ty,
                    )
                    .is_some())
                    && analysis.has_identity_preserved_locals
                    && analysis
                        .identity_preserved_locals
                        .get(idx)
                        .copied()
                        .unwrap_or(false);
                let cell = if preserve_identity {
                    fb.cell_preserving_identity(local.ty, boxed, origin)
                } else {
                    fb.cell(local.ty, boxed, origin)
                };
                kinds.push(LocalKind::Cell(cell));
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
        let local_has_user_name = match origins {
            Some(origins) => (0..locals.len())
                .map(|idx| {
                    origins
                        .locals
                        .get(LocalId(idx as u32))
                        .and_then(|id| origins.origin(*id))
                        .is_some_and(|origin| origin.local_name.is_some())
                })
                .collect(),
            None => Vec::new(),
        };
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
            block_folds,
            undefined: Vec::new(),
            undefined_seen: vec![false; locals.len()],
            current_def: vec![LocalDefs::Empty; locals.len()],
            num_blocks: n,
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
            params: Vec::new(),
            param_idx: Vec::new(),
            has_removed_params: false,
            terms: IndexVec::from_elem(None, n),
            block: SsaBlockId::ENTRY,
            origin: NO_ORIGIN,
            statement_base,
            local_of_value: Vec::new(),
            local_has_user_name,
            uninit_values: Vec::new(),
        }
    }

    #[inline]
    fn record_undefined(&mut self, local: LocalId) {
        let idx = local.0 as usize;
        if let Some(seen) = self.undefined_seen.get_mut(idx) {
            if !*seen {
                *seen = true;
                self.undefined.push(local);
            }
        }
    }

    #[inline]
    fn param_idx_of(&self, value: ValueId) -> Option<usize> {
        let raw = self.param_idx.get(value.0 as usize).copied()?;
        (raw != NONE_IDX).then_some(raw as usize)
    }

    #[inline]
    fn param_of(&self, value: ValueId) -> Option<&Param> {
        self.param_idx_of(value).map(|i| &self.params[i])
    }

    #[inline]
    fn set_local_of_value(&mut self, value: ValueId, local: LocalId) {
        let idx = value.0 as usize;
        if idx >= self.local_of_value.len() {
            self.local_of_value.resize(idx + 1, NONE_IDX);
        }
        self.local_of_value[idx] = local.0;
    }

    #[inline]
    fn is_uninit_value(&self, value: ValueId) -> bool {
        self.uninit_values
            .get(value.0 as usize)
            .copied()
            .unwrap_or(false)
    }

    // -- origins ------------------------------------------------------------------------------

    fn statement_origin(&self, block: BlockId, index: usize) -> OriginId {
        let flat = self.statement_base[block] + index;
        match self.origins {
            Some(origins) => origins.statements.get(flat).copied().unwrap_or(NO_ORIGIN),
            None => deferred_stmt_origin(flat),
        }
    }

    fn terminator_origin(&self, block: BlockId) -> OriginId {
        match self.origins {
            Some(origins) => origins.terminators.get(block).copied().unwrap_or(NO_ORIGIN),
            None => deferred_term_origin(block),
        }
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
        let is_unit = self.analysis.has_identity_preserved_locals
            && matches!(kind, OpKind::Const(ConstTree::Unit));
        let block = self.rblock();
        let v = self.fb.op(block, kind, ty, self.origin);
        if is_unit {
            let idx = v.0 as usize;
            if idx >= self.uninit_values.len() {
                self.uninit_values.resize(idx + 1, false);
            }
            self.uninit_values[idx] = true;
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
        self.current_def[local.0 as usize].set(block, value, self.num_blocks);
        let v_idx = value.0 as usize;
        let existing = self.local_of_value.get(v_idx).copied().unwrap_or(NONE_IDX);
        if existing == NONE_IDX {
            self.set_local_of_value(value, local);
        } else if existing != local.0
            && !self.has_user_name(LocalId(existing))
            && self.has_user_name(local)
        {
            self.local_of_value[v_idx] = local.0;
        }
    }

    #[inline]
    fn has_user_name(&self, local: LocalId) -> bool {
        self.local_has_user_name
            .get(local.0 as usize)
            .copied()
            .unwrap_or(false)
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
            if let Some(value) = self.current_def[local.0 as usize].get(current) {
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
        let p_idx = self.params.len() as u32;
        self.params.push(Param {
            value: param,
            block,
            local,
            state: ParamState::Live {
                operands: vec![None; count],
            },
            users: Vec::new(),
        });
        let v_idx = param.0 as usize;
        if v_idx >= self.param_idx.len() {
            self.param_idx.resize(v_idx + 1, NONE_IDX);
        }
        self.param_idx[v_idx] = p_idx;
        self.set_local_of_value(param, local);
        param
    }

    /// Reads the parameter's local in every predecessor. `None` when one predecessor has no
    /// definition (the local gets demoted; the parameter stays as a placeholder in a pass whose
    /// result is discarded).
    fn add_param_operands(&mut self, param: ValueId) -> Option<ValueId> {
        let p_idx = self.param_idx_of(param).expect("param was registered");
        let (local, block) = (self.params[p_idx].local, self.params[p_idx].block);
        let n_preds = self.preds[block].len();
        let mut undefined = false;
        for index in 0..n_preds {
            let pred = self.preds[block][index];
            match self.read_variable(local, pred) {
                Some(value) => {
                    // Reading a predecessor can recursively remove a parameter. Register
                    // this use on its surviving value so later simplifications notify us.
                    let value = self.resolve(value);
                    if let ParamState::Live { operands } = &mut self.params[p_idx].state {
                        operands[index] = Some(value);
                    }
                    if let Some(val_p_idx) = self.param_idx_of(value) {
                        self.params[val_p_idx].users.push(p_idx as u32);
                    }
                }
                None => {
                    undefined = true;
                    self.record_undefined(local);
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
        let p_idx = self.param_idx_of(param).expect("param was registered");
        let same = match &self.params[p_idx].state {
            ParamState::Replaced(rep) => return self.resolve(*rep),
            ParamState::Live { operands } => {
                let mut same: Option<ValueId> = None;
                for &op in operands {
                    let Some(v) = op else { continue };
                    let operand = self.resolve(v);
                    if Some(operand) == same || operand == param {
                        continue;
                    }
                    if same.is_some() {
                        // Two distinct operands: not trivial.
                        return param;
                    }
                    same = Some(operand);
                }
                same
            }
        };
        let Some(same) = same else {
            // Only itself: unreachable in a well-formed body; keep the parameter.
            return param;
        };
        self.params[p_idx].state = ParamState::Replaced(same);
        self.has_removed_params = true;
        // Every parameter that used this one may have become trivial.
        let users = std::mem::take(&mut self.params[p_idx].users);
        let same_p_idx = self.param_idx_of(same);
        for user_p_idx in users {
            let user_i = user_p_idx as usize;
            let user = self.params[user_i].value;
            if user == param {
                continue;
            }
            if self.params[user_i].is_live() {
                if let Some(sp) = same_p_idx {
                    self.params[sp].users.push(user_p_idx);
                }
                self.try_remove_trivial(user);
            }
        }
        same
    }

    /// Follows the replacement chain of a removed parameter.
    #[inline]
    fn resolve(&self, mut value: ValueId) -> ValueId {
        if !self.has_removed_params {
            return value;
        }
        let mut steps = 0;
        let limit = self.params.len();
        while let Some(next) = self.param_of(value).and_then(Param::replacement) {
            value = next;
            steps += 1;
            if steps > limit {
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
        for oi in 0..self.order.len() {
            let block = self.order[oi];
            self.fill(block)?;
            self.filled[block] = true;
            // Seal every successor whose predecessors are now all filled.
            let n_succ = self.successors[block].len();
            for si in 0..n_succ {
                let successor = self.successors[block][si];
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
        self.origin = match self.origins {
            Some(origins) => origins.terminators.first().copied().unwrap_or(NO_ORIGIN),
            None => deferred_term_origin(BlockId(0)),
        };
        let spread = self.fn_body.signature.abi.spread;
        let mut param_values: Vec<(LocalId, ValueId)> = Vec::new();
        for (local_id, local) in self.locals.iter_enumerated() {
            if local.role != LocalRole::Argument {
                continue;
            }
            let origin = self.local_origin(local_id);
            if let Some(spread) = spread.filter(|spread| spread.local == local_id) {
                let Some(TypeKind::Tuple(elements)) =
                    self.table.get(local.ty).map(|descriptor| &descriptor.kind)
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
        for index in 0..self.kinds.len() {
            if let LocalKind::Cell(cell) = self.kinds[index] {
                self.origin = self.local_origin(LocalId(index as u32));
                self.effect(OpKind::CellAlloc(cell));
            }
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
        let fold = self.block_folds[src_block];
        if fold == BlockConstFold::Unreachable {
            // Entering a block containing an unconditional compile-time-false `Assume` is
            // immediate UB; no JIR-S `StatementKind` can branch, unwind, loop, or perform I/O,
            // so the entire block and its outgoing edges collapse to `Unreachable`.
            self.origin = self.terminator_origin(src_block);
            self.terms[block] = Some(TermShape::Unreachable);
            return Ok(());
        }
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
        let shape = match fold {
            BlockConstFold::SwitchTarget(target) => {
                TermShape::Goto(SsaBlockId::from_source(target))
            }
            BlockConstFold::None => self.terminator(&data.terminator)?,
            BlockConstFold::Unreachable => unreachable!("handled before statement lowering"),
        };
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
                    self.record_undefined(local);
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
                if self.analysis.has_identity_preserved_locals
                    && self
                        .analysis
                        .identity_preserved_locals
                        .get(local.0 as usize)
                        .copied()
                        .unwrap_or(false)
                    && !self.is_uninit_value(value)
                {
                    let prev = if self.sealed[self.block] {
                        self.read_variable(local, self.block)
                    } else {
                        self.current_def[local.0 as usize].get(self.block)
                    };
                    if let Some(prev) = prev {
                        if !self.is_uninit_value(prev) {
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
        if let Some(reference) = self.analysis.lookup_reference(self.table, ty, mutable) {
            return Ok(reference);
        }
        if placeholder_view_ok(self.table, ty) {
            return Ok(ty);
        }
        // A pointer-typed place with no reference type in the table: the view is consumed by the
        // op right after it and its type is never inspected (`plan.rs`, "Synthetic views"), so
        // any non-pointer type of the table stands in. Deterministic: the first that qualifies.
        let stand_in = *self.analysis.stand_in_view_ty.get_or_init(|| {
            std::iter::once(self.fn_body.signature.result)
                .chain(self.fn_body.signature.arguments.iter().copied())
                .chain(self.table.ids())
                .find(|candidate| placeholder_view_ok(self.table, *candidate))
        });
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
                field: field.as_u32(),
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
            Projection::Downcast { variant } => Proj::Downcast {
                variant: variant.as_u32(),
            },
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
                            field: field.as_u32(),
                        },
                        *ty,
                    ));
                    cur_ty = *ty;
                    variant = None;
                }
                Projection::Downcast { variant: v } if simple => variant = Some(v.as_u32()),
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
        let mut variant: Option<VariantIdx> = None;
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
                            f.key == mires_object::jir::types::FieldKey::Transparent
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

    /// Resolves the type reached after stepping `projections` from `local`'s type.
    fn projection_prefix_ty(&self, local: LocalId, projections: &[Projection]) -> Option<TypeId> {
        let mut cur_ty = self.local_ty(local);
        for proj in projections {
            match proj {
                Projection::Field { ty, .. }
                | Projection::OpaqueCast(ty)
                | Projection::UnwrapUnsafeBinder(ty) => cur_ty = *ty,
                Projection::Deref => cur_ty = self.table.pointee(cur_ty)?,
                Projection::Index(_) | Projection::ConstantIndex { .. } => {
                    let peeled = self.table.peeled(cur_ty);
                    cur_ty = match self.table.get(peeled)?.kind {
                        TypeKind::Array { element, .. } | TypeKind::Slice(element) => element,
                        _ => return None,
                    };
                }
                Projection::Downcast { .. } => {}
                Projection::Subslice { .. } => return None,
            }
        }
        Some(cur_ty)
    }

    /// Writes `value` to a place.
    fn write_place(&mut self, place: &Place, value: ValueId) -> Result<(), Decline> {
        if place.projection.is_empty() {
            self.write_bare_local(place.local, value);
            return Ok(());
        }
        // Writing the sole non-ZST payload field (optionally through trailing transparent
        // single-field newtypes) of an `ErrBox`, `TypeofUnion`, or `TaggedInt` enum
        // (`((p as V).f) = v`, e.g. from `Result::clone` or MIR enum assembly) replaces the
        // whole parent place with the constructed variant so indirect/packed payloads inside
        // direct enums never try to overwrite an uninitialized or differently-tagged slot in place.
        if place.projection.len() >= 2 {
            // Walk back across any trailing non-ZST single-field transparent wrapper projections
            // (e.g. `(((p as Signal).0).0) = nz`) so we locate the `(Downcast, Field)` pair on the
            // enclosing specialized enum.
            let mut split = place.projection.len();
            let mut trailing_wrappers: Vec<(TypeId, FieldIdx)> = Vec::new();
            while split >= 3 {
                let Projection::Field { field: tf_idx, .. } = place.projection[split - 1] else {
                    break;
                };
                let Some(wrapper_ty) =
                    self.projection_prefix_ty(place.local, &place.projection[..split - 1])
                else {
                    break;
                };
                let Some(tf) = self.table.transparent_field(wrapper_ty) else {
                    break;
                };
                if tf.field != tf_idx {
                    break;
                }
                trailing_wrappers.push((wrapper_ty, tf_idx));
                split -= 1;
            }
            if split >= 2 {
                if let (Projection::Downcast { variant: dv }, Projection::Field { field: df, .. }) =
                    (&place.projection[split - 2], &place.projection[split - 1])
                {
                    let prefix = &place.projection[..split - 2];
                    if let Some(parent_ty) = self.projection_prefix_ty(place.local, prefix) {
                        let parent_peeled = self.table.peeled(parent_ty);
                        let target_field = match self.table.enum_repr(parent_peeled) {
                            Some(EnumRepr::Specialized(SpecializedEnumRepr::ErrBox {
                                ok_variant,
                                ok_field,
                                err_variant,
                                err_field,
                            })) => {
                                if *dv == ok_variant && *df == ok_field {
                                    Some(ok_field)
                                } else if *dv == err_variant && *df == err_field {
                                    Some(err_field)
                                } else {
                                    None
                                }
                            }
                            Some(EnumRepr::Specialized(SpecializedEnumRepr::TypeofUnion(tu))) => tu
                                .variant(*dv)
                                .and_then(mires_object::jir::types::TypeofVariant::field_idx)
                                .filter(|&f| f == *df),
                            Some(EnumRepr::Specialized(SpecializedEnumRepr::TaggedInt(ti))) => ti
                                .variant(*dv)
                                .and_then(mires_object::jir::types::TaggedIntVariant::field_idx)
                                .filter(|&f| f == *df),
                            _ => None,
                        };
                        if let Some(target_field) = target_field {
                            let mut wrapped_val = value;
                            let mut wrappers_ok = true;
                            for (wrapper_ty, tf_idx) in trailing_wrappers {
                                let w_fields: Vec<TypeId> = self
                                    .table
                                    .get(wrapper_ty)
                                    .and_then(|d| match &d.kind {
                                        TypeKind::Adt {
                                            kind:
                                                AdtKind::Struct { fields, .. }
                                                | AdtKind::Union { fields, .. },
                                            ..
                                        } => Some(fields.iter().map(|f| f.ty).collect()),
                                        _ => None,
                                    })
                                    .unwrap_or_default();
                                if tf_idx.as_usize() >= w_fields.len() {
                                    wrappers_ok = false;
                                    break;
                                }
                                let is_union = matches!(
                                    self.table.get(wrapper_ty).map(|d| &d.kind),
                                    Some(TypeKind::Adt {
                                        kind: AdtKind::Union { .. },
                                        ..
                                    })
                                );
                                let agg_fields: Vec<ValueId> = if is_union {
                                    vec![wrapped_val]
                                } else {
                                    w_fields
                                        .into_iter()
                                        .enumerate()
                                        .map(|(i, fty)| {
                                            if i == tf_idx.as_usize() {
                                                wrapped_val
                                            } else {
                                                self.op(OpKind::Const(ConstTree::Unit), fty)
                                            }
                                        })
                                        .collect()
                                };
                                wrapped_val = self.op(
                                    OpKind::Aggregate {
                                        ty: wrapper_ty,
                                        variant: 0,
                                        active_field: is_union.then_some(tf_idx.as_u32()),
                                        fields: agg_fields,
                                    },
                                    wrapper_ty,
                                );
                            }
                            if wrappers_ok {
                                let variant_fields: Vec<TypeId> = self
                                    .table
                                    .variant(parent_peeled, *dv)
                                    .map(|v| v.fields.iter().map(|f| f.ty).collect())
                                    .unwrap_or_default();
                                if target_field.as_usize() < variant_fields.len() {
                                    let fields: Vec<ValueId> = variant_fields
                                        .into_iter()
                                        .enumerate()
                                        .map(|(i, fty)| {
                                            if i == target_field.as_usize() {
                                                wrapped_val
                                            } else {
                                                self.op(OpKind::Const(ConstTree::Unit), fty)
                                            }
                                        })
                                        .collect();
                                    let whole = self.op(
                                        OpKind::Aggregate {
                                            ty: parent_ty,
                                            variant: dv.as_u32(),
                                            active_field: None,
                                            fields,
                                        },
                                        parent_ty,
                                    );
                                    let parent_place = Place {
                                        local: place.local,
                                        projection: prefix.to_vec(),
                                        ty: parent_ty,
                                    };
                                    return self.write_place(&parent_place, whole);
                                }
                            }
                        }
                    }
                }
            }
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
            let preserve_identity = (self.table.is_indirect(place.ty)
                || crate::lower::js::byte_layout_union::byte_layout_union_size_table(
                    self.table, place.ty,
                )
                .is_some())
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
            // Fall through to `BorrowView { root, path: [Proj::Field], mutable: true }` +
            // `StoreThrough` so field-flattening (`FlatFieldsPlan`), PEA, GVN, and DCE all see
            // the mutation anchored to `place.local` while JS lowering preserves field identity
            // when `place.local` is unflattened.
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
                Projection::Downcast { variant: v } => variant = Some(v.as_u32()),
                Projection::Field { field, ty } => {
                    steps.push((variant.take(), field.as_u32(), *ty));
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
            Constant::Scalar { bits, width } => ConstTree::Scalar {
                bits: *bits,
                width: *width,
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
                    width: IntWidth::W8,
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
                let idx = place.local.0 as usize;
                let local_preserved = self.analysis.has_identity_preserved_locals
                    && self
                        .analysis
                        .identity_preserved_locals
                        .get(idx)
                        .copied()
                        .unwrap_or(false);
                // Moving a sub-place out of an identity-preserved local (`w = Wrap { ... }`) or a
                // mutable/raw-borrowed indirect local (`*pw = Wrap { ... }`) must detach from the
                // parent's JS child objects so a later `__rt.overwrite` -> `_overwrite_child`
                // cannot mutate or alias the moved-out value.
                let partial_move_from_mut_or_raw = !place.projection.is_empty()
                    && self.analysis.has_mut_or_raw_borrowed_indirect_locals
                    && self
                        .analysis
                        .mut_or_raw_borrowed_indirect_locals
                        .get(idx)
                        .copied()
                        .unwrap_or(false);
                let preserved = local_preserved
                    || partial_move_from_mut_or_raw
                    || place
                        .projection
                        .iter()
                        .any(|p| matches!(p, Projection::Deref))
                    || (!self.analysis.identity_preserved_fields.is_empty()
                        && leading_field(place).is_some_and(|(downcast, field, _)| {
                            self.analysis.identity_preserved_fields.contains(&(
                                place.local,
                                downcast,
                                field,
                            ))
                        }));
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
                            variant: variant.as_u32(),
                            active_field: active_field.map(FieldIdx::as_u32),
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
            .map(|descriptor| &descriptor.kind);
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

    fn set_discriminant(&mut self, place: &Place, variant: VariantIdx) -> Result<(), Decline> {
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
                    .variant(self.table.peeled(place.ty), none_variant)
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
        if let Some((ok_variant, _, err_variant, _)) = repr.err_box_variants() {
            if variant == ok_variant || variant == err_variant {
                // Writing `((res as Ok).ok_field)` or `((res as Err).err_field)` already wrote the
                // complete `ErrBox` value (`v` or `new $er(e)`) to `place`.
                return Ok(());
            }
        }
        if let Some(tu) = repr.typeof_union() {
            let Some(tv) = tu.variant(variant) else {
                return Err(decline(
                    OpClass::Statement,
                    "SetDiscriminant of an out-of-range TypeofUnion enum variant",
                ));
            };
            if tv.tag == mires_object::jir::types::TypeofTag::Null {
                let null_fields = self
                    .table
                    .variant(self.table.peeled(place.ty), variant)
                    .map_or(0, |v| v.fields.len());
                let tag = self.op(
                    OpKind::Const(ConstTree::Variant {
                        variant,
                        fields: vec![ConstTree::Unit; null_fields],
                    }),
                    place.ty,
                );
                return self.write_place(place, tag);
            }
            // Writing `((p as V).f) = payload` already wrote the complete unboxed value to `place`.
            return Ok(());
        }
        if let Some(ti) = repr.tagged_int() {
            let Some(tv) = ti.variant(variant) else {
                return Err(decline(
                    OpClass::Statement,
                    "SetDiscriminant of an out-of-range TaggedInt enum variant",
                ));
            };
            if tv.is_unit() {
                let unit_fields = self
                    .table
                    .variant(self.table.peeled(place.ty), variant)
                    .map_or(0, |v| v.fields.len());
                let tag = self.op(
                    OpKind::Const(ConstTree::Variant {
                        variant,
                        fields: vec![ConstTree::Unit; unit_fields],
                    }),
                    place.ty,
                );
                return self.write_place(place, tag);
            }
            // Writing `((p as V).f) = payload` already wrote the complete packed numeric value.
            return Ok(());
        }
        let object_form = matches!(
            repr,
            EnumRepr::Wire(WireEnumRepr::Tag { fieldless: false } | WireEnumRepr::State)
                | EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false })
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
                    self.effect(OpKind::SetDiscriminant {
                        base,
                        variant: variant.as_u32(),
                    });
                }
                LocalKind::Cell(cell) => {
                    let ty = self.local_ty(place.local);
                    // A variant with no fields has nothing in the storage to keep, so the write
                    // is the whole value. Loading the cell instead would read storage that may
                    // not hold a value yet: MIR can give a local its value by `SetDiscriminant`
                    // alone (`assembly.rs`), and a load of an uninitialized cell is undefined.
                    let peeled = self.table.peeled(ty);
                    let fieldless = self.table.enum_repr(peeled)
                        != Some(EnumRepr::Wire(WireEnumRepr::State))
                        && self
                            .table
                            .variant(peeled, variant)
                            .is_some_and(|descriptor| descriptor.fields.is_empty());
                    if fieldless && self.table.peeled(ty) == self.table.peeled(place.ty) {
                        let whole = self.op(
                            OpKind::Aggregate {
                                ty: place.ty,
                                variant: variant.as_u32(),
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
                    self.effect(OpKind::SetDiscriminant {
                        base,
                        variant: variant.as_u32(),
                    });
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
        self.effect(OpKind::SetDiscriminant {
            base,
            variant: variant.as_u32(),
        });
        Ok(())
    }

    // -- terminators --------------------------------------------------------------------------

    fn terminator(&mut self, terminator: &Terminator) -> Result<TermShape, Decline> {
        Ok(match terminator {
            Terminator::Goto(target) => TermShape::Goto(SsaBlockId::from_source(*target)),
            Terminator::FalseEdge { real, .. } | Terminator::FalseUnwind { real, .. } => {
                TermShape::Goto(SsaBlockId::from_source(*real))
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
                // A zero-sized result returns nothing, assigned or not.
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
                            self.record_undefined(ret);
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
                        Some("is_val_statically_known" | "ub_checks" | "contract_checks")
                    )
        );
        if folded_false {
            // Compile-time-false on this target: the printer already spells these intrinsics
            // `false` (`js/intrinsics.rs`), but only a `Const` lets `opt::dce` fold the
            // `if (false)` arm away. Folded under the same flag as the `RuntimeCheck` switches
            // ([`build_with`]), so the `off` lane's text is untouched.
            let kind = OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            });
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
            } => CallLikeThrowingOpKind::Intrinsic {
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
                CallLikeThrowingOpKind::Call {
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
                op: Box::new(InvokeOp::call_like(result, self.origin, kind)),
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
    fn finish(mut self) -> Result<(Func, Vec<u32>), Decline> {
        // Edge arguments: for each (pred, succ), the operands of succ's surviving params.
        let mut edge_args: HashMap<(SsaBlockId, SsaBlockId), Vec<ValueId>> = HashMap::new();
        for block in self.successors.indices() {
            if !self.reachable[block] || self.preds[block].is_empty() {
                continue;
            }
            let block_params = &self.fb.func().blocks[block.to_rblock()].params;
            if block_params.is_empty() {
                continue;
            }
            let kept: Vec<ValueId> = block_params
                .iter()
                .copied()
                .filter(|&param| self.param_of(param).is_none_or(Param::is_live))
                .collect();
            if kept.is_empty() {
                continue;
            }
            for (index, pred) in self.preds[block].iter().enumerate() {
                let mut args = Vec::with_capacity(kept.len());
                for &param in &kept {
                    let operand = self.param_of(param).and_then(|info| match &info.state {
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
        let has_removed = self.has_removed_params;
        let params_table = std::mem::take(&mut self.params);
        let param_idx = std::mem::take(&mut self.param_idx);
        let resolve = |v: ValueId| -> ValueId {
            if !has_removed {
                return v;
            }
            let mut value = v;
            let mut steps = 0;
            let limit = params_table.len();
            while let Some(raw) = param_idx.get(value.0 as usize).copied() {
                if raw == NONE_IDX {
                    break;
                }
                let Some(next) = params_table[raw as usize].replacement() else {
                    break;
                };
                value = next;
                steps += 1;
                if steps > limit {
                    break;
                }
            }
            value
        };
        let mut terms = std::mem::take(&mut self.terms);
        let local_of_value = std::mem::take(&mut self.local_of_value);
        let origins = self.origins;
        let mut func = self.fb.finish();
        // A value that defines a MIR local carries the local's origin, whose `local_name` is
        // what the value is named after.
        if let Some(origins) = origins {
            for (v_idx, &local_raw) in local_of_value.iter().enumerate() {
                if local_raw != NONE_IDX {
                    if let Some(def) = func.values.get_mut(ValueId(v_idx as u32)) {
                        if let Some(&origin) = origins.locals.get(LocalId(local_raw)) {
                            def.origin = origin;
                        }
                    }
                }
            }
        }
        let mut removed_bits: Vec<bool> = Vec::new();
        if has_removed {
            removed_bits.resize(func.values.len(), false);
            for info in &params_table {
                if !info.is_live() {
                    if let Some(slot) = removed_bits.get_mut(info.value.0 as usize) {
                        *slot = true;
                    }
                }
            }
            for block in &mut func.blocks {
                block
                    .params
                    .retain(|param| !removed_bits.get(param.0 as usize).copied().unwrap_or(false));
                for op in &mut block.plain_ops {
                    op.kind.visit_values_mut(|v| *v = resolve(*v));
                }
            }
        }
        for (block, slot) in terms.iter_enumerated_mut() {
            let Some(shape) = slot.take() else {
                continue;
            };
            let mut take_args = |target: SsaBlockId, clone_needed: bool| -> Vec<ValueId> {
                if edge_args.is_empty() {
                    return Vec::new();
                }
                if clone_needed {
                    edge_args.get(&(block, target)).cloned().unwrap_or_default()
                } else {
                    edge_args.remove(&(block, target)).unwrap_or_default()
                }
            };
            let term = match shape {
                TermShape::Goto(target) => {
                    let a = take_args(target, false);
                    RTerm::Goto(BlockTarget::new(target.to_rblock(), a))
                }
                TermShape::Invoke {
                    mut op,
                    normal,
                    unwind,
                } => {
                    if has_removed {
                        op.visit_values_mut(|v| *v = resolve(*v));
                    }
                    let same = normal == unwind;
                    let norm_args = take_args(normal, same);
                    let unw_args = take_args(unwind, false);
                    RTerm::Invoke {
                        op,
                        normal: BlockTarget::new(normal.to_rblock(), norm_args),
                        unwind: BlockTarget::new(unwind.to_rblock(), unw_args),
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
                                BlockTarget::new(target.to_rblock(), take_args(target, true)),
                            )
                        })
                        .collect(),
                    default: BlockTarget::new(default.to_rblock(), take_args(default, true)),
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
        if !has_removed {
            return Ok((func, local_of_value));
        }
        let remap = compact_values_dense(&mut func, &removed_bits);
        let mut remapped_locals = vec![NONE_IDX; func.values.len()];
        for (old_v, &local_raw) in local_of_value.iter().enumerate() {
            if local_raw != NONE_IDX {
                if let Some(Some(nv)) = remap.get(old_v).copied() {
                    remapped_locals[nv.0 as usize] = local_raw;
                }
            }
        }
        Ok((func, remapped_locals))
    }
}

/// Removes the values in `dead` (unreferenced by construction) from the function's value table,
/// renumbering every remaining reference.
///
/// `pub(crate)` because `opt/dce.rs` deletes definitions too, and a value with no definition site
/// is what `Func::verify` rejects with "value vN is never defined".
pub(crate) fn compact_values(func: &mut Func, dead: &BTreeSet<ValueId>) {
    if dead.is_empty() {
        return;
    }
    let mut dead_bits = vec![false; func.values.len()];
    for &v in dead {
        if let Some(slot) = dead_bits.get_mut(v.0 as usize) {
            *slot = true;
        }
    }
    let _ = compact_values_dense(func, &dead_bits);
}

fn compact_values_dense(func: &mut Func, dead: &[bool]) -> Vec<Option<ValueId>> {
    let mut map: Vec<Option<ValueId>> = Vec::with_capacity(func.values.len());
    let mut values = IndexVec::with_capacity(func.values.len());
    for (v, def) in func.values.iter_enumerated() {
        if dead.get(v.0 as usize).copied().unwrap_or(false) {
            map.push(None);
        } else {
            map.push(Some(values.push(*def)));
        }
    }
    let renumber = |v: ValueId| -> ValueId { map[v.0 as usize].unwrap_or(v) };
    func.values = values;
    for block in &mut func.blocks {
        for v in &mut block.params {
            *v = renumber(*v);
        }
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
        [Projection::Field { field, .. }] => (None, Some(field.as_u32())),
        [Projection::Downcast { variant }, Projection::Field { field, .. }] => {
            (Some(variant.as_u32()), Some(field.as_u32()))
        }
        _ => (None, None),
    }
}

/// Compile-time decision obtained by folding `RuntimeCheck` operands (`ub_checks`) and
/// compile-time-false `Assume` statements within a single MIR basic block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BlockConstFold {
    None,
    /// The block unconditionally executes `assume(false)` — for example rustc's
    /// `UnreachablePropagation` lowering of `ub_checks()` inside `hint::unreachable_unchecked`
    /// or `NonZero::new_unchecked` when `-Cdebug-assertions=off`. Entering the block is
    /// immediate UB, so its body and outgoing edges (normal and cleanup) are dead code.
    Unreachable,
    /// A `Switch` whose discriminant evaluates to a compile-time `RuntimeCheck(value)` takes its
    /// decided edge, leaving the dead `precondition_check` arm out of the SSA graph.
    SwitchTarget(BlockId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum KnownBlockBool {
    RuntimeCheck(bool),
    ConstScalarFalse,
}

fn eval_known_block_bool(
    operand: &Operand,
    known: &[(LocalId, KnownBlockBool)],
) -> Option<KnownBlockBool> {
    match &operand.kind {
        OperandKind::RuntimeCheck(value) => Some(KnownBlockBool::RuntimeCheck(*value)),
        OperandKind::Constant(Constant::Scalar { bits: 0, .. }) => {
            Some(KnownBlockBool::ConstScalarFalse)
        }
        OperandKind::Copy(place) | OperandKind::Move(place) if place.projection.is_empty() => known
            .iter()
            .find_map(|&(local, val)| (local == place.local).then_some(val)),
        OperandKind::Copy(_) | OperandKind::Move(_) | OperandKind::Constant(_) => None,
    }
}

fn eval_rvalue_known_bool(
    value: &Rvalue,
    known: &[(LocalId, KnownBlockBool)],
) -> Option<KnownBlockBool> {
    match value {
        Rvalue::Use(op) => eval_known_block_bool(op, known),
        Rvalue::Unary {
            op: UnaryOp::Not,
            value: op,
        } => match eval_known_block_bool(op, known) {
            Some(KnownBlockBool::RuntimeCheck(v)) => Some(KnownBlockBool::RuntimeCheck(!v)),
            _ => None,
        },
        Rvalue::Binary {
            op: BinaryOp::BitAnd,
            left,
            right,
        } if matches!(
            eval_known_block_bool(left, known),
            Some(KnownBlockBool::RuntimeCheck(false))
        ) || matches!(
            eval_known_block_bool(right, known),
            Some(KnownBlockBool::RuntimeCheck(false))
        ) =>
        {
            Some(KnownBlockBool::RuntimeCheck(false))
        }
        Rvalue::Binary {
            op: BinaryOp::BitOr,
            left,
            right,
        } if matches!(
            eval_known_block_bool(left, known),
            Some(KnownBlockBool::RuntimeCheck(true))
        ) || matches!(
            eval_known_block_bool(right, known),
            Some(KnownBlockBool::RuntimeCheck(true))
        ) =>
        {
            Some(KnownBlockBool::RuntimeCheck(true))
        }
        _ => None,
    }
}

fn set_known_block_bool(
    known: &mut Vec<(LocalId, KnownBlockBool)>,
    local: LocalId,
    val: Option<KnownBlockBool>,
) {
    if let Some(val) = val {
        if let Some((_, slot)) = known.iter_mut().find(|(l, _)| *l == local) {
            *slot = val;
        } else {
            known.push((local, val));
        }
    } else {
        known.retain(|(l, _)| *l != local);
    }
}

fn fold_block_runtime_checks(block: &BasicBlock) -> BlockConstFold {
    let mut known: Vec<(LocalId, KnownBlockBool)> = Vec::new();
    for stmt in &block.statements {
        match &stmt.kind {
            StatementKind::Assume(op) => {
                if matches!(
                    eval_known_block_bool(op, &known),
                    Some(KnownBlockBool::RuntimeCheck(false) | KnownBlockBool::ConstScalarFalse)
                ) {
                    return BlockConstFold::Unreachable;
                }
            }
            StatementKind::Assign { destination, value } => {
                if destination.projection.contains(&Projection::Deref) {
                    // A write through a pointer could alias any previously address-taken local.
                    known.clear();
                } else if !destination.projection.is_empty() {
                    set_known_block_bool(&mut known, destination.local, None);
                } else {
                    let evaluated = eval_rvalue_known_bool(value, &known);
                    set_known_block_bool(&mut known, destination.local, evaluated);
                }
            }
            StatementKind::SetDiscriminant { place, .. } => {
                if place.projection.contains(&Projection::Deref) {
                    known.clear();
                } else {
                    set_known_block_bool(&mut known, place.local, None);
                }
            }
            StatementKind::StorageLive(local) | StatementKind::StorageDead(local) => {
                set_known_block_bool(&mut known, *local, None);
            }
            StatementKind::CopyNonOverlapping { .. } => {
                known.clear();
            }
            StatementKind::Nop => {}
        }
    }
    if let Terminator::Switch {
        discriminant,
        targets,
        otherwise,
    } = &block.terminator
    {
        if let Some(KnownBlockBool::RuntimeCheck(value)) =
            eval_known_block_bool(discriminant, &known)
        {
            let wanted = u128::from(value);
            return BlockConstFold::SwitchTarget(
                targets
                    .iter()
                    .find(|(case, _)| *case == wanted)
                    .map_or(*otherwise, |(_, target)| *target),
            );
        }
    }
    BlockConstFold::None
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

fn block_successors(terminator: &Terminator, fold: BlockConstFold) -> Vec<SsaBlockId> {
    match fold {
        BlockConstFold::Unreachable => return Vec::new(),
        BlockConstFold::SwitchTarget(target) => return vec![SsaBlockId::from_source(target)],
        BlockConstFold::None => {}
    }
    match terminator {
        Terminator::Goto(target) => vec![SsaBlockId::from_source(*target)],
        Terminator::Switch {
            targets, otherwise, ..
        } => {
            let mut out = Vec::with_capacity(targets.len() + 1);
            for &(_, target) in targets {
                out.push(SsaBlockId::from_source(target));
            }
            out.push(SsaBlockId::from_source(*otherwise));
            out
        }
        Terminator::Call(call) => call
            .target
            .into_iter()
            .map(SsaBlockId::from_source)
            .collect(),
        Terminator::Drop { target, .. } | Terminator::Assert { target, .. } => {
            vec![SsaBlockId::from_source(*target)]
        }
        Terminator::FalseEdge { real, .. } | Terminator::FalseUnwind { real, .. } => {
            vec![SsaBlockId::from_source(*real)]
        }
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
        FieldDescriptor, FieldKey, IntFacts, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, StructMeta, TypeDescriptor,
    };

    #[test]
    fn use_after_move_demotes_only_offending_local_and_keeps_move_checking_enabled() {
        const BOOL: TypeId = TypeId(1);
        const I32: TypeId = TypeId(2);
        const PAIR: TypeId = TypeId(3);

        let mut interns = Interns::new();
        let mk_js = |peeled, shape, is_indirect, needs_clone| {
            let mut js = JsFacts::plain(peeled);
            js.is_indirect = is_indirect;
            js.needs_clone = needs_clone;
            js.shape = shape;
            js
        };
        interns.intern_type(TypeDescriptor {
            id: BOOL,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: mk_js(BOOL, JsShape::Plain, false, false),
        });
        interns.intern_type(TypeDescriptor {
            id: I32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: mk_js(
                I32,
                JsShape::Int(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                false,
                false,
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
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: StrId(0),
                    fields: IndexVec::from(vec![pair_field]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: mk_js(PAIR, JsShape::Plain, true, true),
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
            kind: OperandKind::Constant(Constant::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
        };
        let c2 = Operand {
            ty: I32,
            kind: OperandKind::Constant(Constant::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
        };
        let mk_pair = |c: Operand| Rvalue::Aggregate {
            kind: AggregateKind::Adt {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 3,
                },
                variant: VariantIdx(0),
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
        let body = Body::Function(mires_object::jir::semantic::FnBody {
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
        mires_object::jir::interns::Interns,
        TypeId,
        TypeId,
        TypeId,
        TypeId,
        TypeId,
    ) {
        use mires_object::jir::semantic::DefinitionId;
        use mires_object::jir::types::{
            AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
            NominalAbi, PinnedBoundary, PointerForm, StructMeta, TransparentField, TypeDescriptor,
            TypeKind,
        };
        use std::num::NonZeroU64;

        let mut interns = mires_object::jir::interns::Interns::new();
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
        let mk_js = JsFacts::plain;

        let mut u64_js = mk_js(u64_ty);
        u64_js.shape = JsShape::Int(IntFacts {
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
            field: FieldIdx(0),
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
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: wrap_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: arr_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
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
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: pair_name,
                    fields: IndexVec::from(vec![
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
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(40, NonZeroU64::new(8).unwrap()),
            js: pair_js,
        });

        let mut insert_ptr = |id: TypeId, kind: TypeKind| {
            let mut js = mk_js(id);
            js.shape = JsShape::Pointer(PointerForm::Slot);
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
        use mires_object::index_vec::IndexVec;
        use mires_object::jir::semantic::{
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
                                        field: FieldIdx(0),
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
            let body = Body::Function(mires_object::jir::semantic::FnBody {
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
